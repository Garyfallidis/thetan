import os

import matplotlib.pyplot as plt
import numpy as np
from dipy.io.image import load_nifti, save_nifti
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dctn, idctn
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
)
from thetan.berserker import X_to_many_3D, berserker2_to_3D_plus_extra, prepare_data_3d

BLOCK = 2                # step 4 works on blocks of 2 x 2 x 2 voxels
CORE_DEPTH = 0.7         # the first core is followed up to 0.7 of its greatest depth, the larger piece at every split


# ===========================================================================
# Step 1: the head mask
# ===========================================================================

def otsu(image, *, nbins=256):
    hist, bin_centers = np.histogram(image, nbins)
    hist = hist.astype(float)
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * bin_centers[1:]) / weight1
    mean2 = (np.cumsum((hist * bin_centers[1:])[::-1]) / weight2[::-1])[::-1]
    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    return bin_centers[:-1][np.argmax(variance12)]


def _largest(region):
    """The largest connected piece of ``region``."""
    pieces, count = label(region)
    if count == 0:
        return np.zeros(region.shape, dtype=bool)
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0
    return pieces == sizes.argmax()


def fill_holes_3d(mask):
    filled = binary_fill_holes(mask)
    for axis in range(mask.ndim):
        slices = np.moveaxis(filled, axis, 0)
        slices = np.stack([binary_fill_holes(s) for s in slices])
        filled = np.moveaxis(slices, 0, axis)
    return filled


def head_mask_auto(data):
    """Step 1.  Head mask with two Otsu thresholds.

    The scan blurred by 5 voxels is split by Otsu, as in outward_drop.py.  Its dark class
    holds air and dim tissue, so Otsu is taken once more inside it.  That second threshold
    is applied to the scan blurred by 1 voxel, so the edge stays on the skin.
    Returns the mask and the two thresholds.
    """
    data = np.asarray(data, dtype='f8')
    blur = gaussian_filter(data, sigma=5.0)
    first = otsu(blur)
    second = otsu(blur[blur < first])
    head = fill_holes_3d(_largest(gaussian_filter(data, sigma=1.0) > second))
    return head, float(first), float(second)


def plot_step1(data, axis=2, save=None):
    """Middle slice of every output of step 1, in the order head_mask_auto computes them."""
    data = np.asarray(data, dtype='f8')
    blur5 = gaussian_filter(data, sigma=5.0)
    first = otsu(blur5)                          # otsu, first call
    second = otsu(blur5[blur5 < first])          # otsu, second call (inside the dark class)
    blur1 = gaussian_filter(data, sigma=1.0)
    above = blur1 > second
    largest = _largest(above)                    # _largest
    head = fill_holes_3d(largest)                # fill_holes_3d = what head_mask_auto returns

    z = data.shape[axis] // 2
    cut = lambda volume: np.take(volume, z, axis=axis).T
    top = np.percentile(data, 99.5)
    panels = [
        (data, 'scan', dict(vmin=0, vmax=top)),
        (blur5, 'blurred by 5 voxels', dict(vmin=0, vmax=top)),
        (blur5 > first, f'otsu, 1st: blur 5 > {first:.0f}', {}),
        ((blur5 > second) & (blur5 < first), f'otsu, 2nd: {second:.0f} to {first:.0f}', {}),
        (blur1, 'blurred by 1 voxel', dict(vmin=0, vmax=top)),
        (above, f'blur 1 > {second:.0f}', {}),
        (largest, '_largest', {}),
        (head, 'fill_holes_3d = head mask', {}),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, (volume, title, limits) in zip(axes.ravel(), panels):
        ax.imshow(cut(volume), cmap='gray', origin='lower', **limits)
        ax.set_title(title)
        ax.axis('off')
    axes[0, 0].contour(cut(head).astype(float), [0.5], colors='r', linewidths=1)   # the result, on the scan
    fig.suptitle(f'Step 1, slice {z} of axis {axis}')
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    plt.show()
    return head, first, second


# ===========================================================================
# Step 2: the edge ratio, with two measures of spread
# ===========================================================================

def edge_ratios(data, perc_min=0, perc_max=98, mult=300, enh=3.0, patch_size=3):
    """Step 2.  W / cv_blur for data already multiplied by the head mask, with two measures of spread.

    W is the scan stretched to 0..900 (0 to its 98th percentile).  In every 3 x 3 x 3 patch of W:
      variance / mean             the measure of outward_drop_best_neckfix.py
      standard deviation / mean   the coefficient of variation
    Each is blurred by 1 voxel (cv_blur) and W is divided by it: the edge ratio.
    Returns a dict: W, var_mean and std_mean (the two cv_blur), ratio_var and ratio_std (the two edge ratios).
    """
    data = np.ascontiguousarray(data, dtype='f8')
    value_range = np.percentile(data, q=(perc_min, perc_max))
    W = enh * (mult * np.ascontiguousarray(np.interp(data, value_range, (0, 1)), dtype='f8'))
    rows = W.shape[0] - patch_size + 1
    shape = (rows, W.shape[1] - patch_size + 1, W.shape[2] - patch_size + 1)
    var_mean = np.empty(shape)
    std_mean = np.empty(shape)
    for start in range(0, rows, 12):
        stop = min(start + 12, rows)
        patches = sliding_window_view(W[start:stop + patch_size - 1], (patch_size,) * 3)
        variance = patches.var(axis=(3, 4, 5))
        mean = patches.mean(axis=(3, 4, 5)) + 1e-12
        var_mean[start:stop] = variance / mean
        std_mean[start:stop] = np.sqrt(variance) / mean
    blur = lambda cv: np.pad(gaussian_filter(cv, sigma=1), pad_width=1, mode='constant', constant_values=0)
    var_mean, std_mean = blur(var_mean), blur(std_mean)
    return dict(W=W, var_mean=var_mean, std_mean=std_mean,
                ratio_var=W / (var_mean + 1e-12), ratio_std=W / (std_mean + 1e-12))


def plot_step2(step2, head, axis=2, save=None):
    """Middle slice of step 2: W, then for each measure of spread its cv_blur and its edge ratio W / cv_blur.

    Every picture is shown from 0 to its 95th percentile inside the head.
    """
    z = head.shape[axis] // 2
    cut = lambda volume: np.take(volume, z, axis=axis).T
    rows = [
        ('variance / mean', step2['var_mean'], step2['ratio_var']),
        ('std / mean', step2['std_mean'], step2['ratio_std']),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 14))
    for row, (name, spread, ratio) in zip(axes, rows):
        panels = [
            (step2['W'], 'W (scan x head mask, stretched to 0..900)'),
            (spread, f'cv_blur: {name}, blurred (bright = edge)'),
            (ratio, f'edge ratio: W / ({name}) (dark = edge)'),
        ]
        for ax, (volume, title) in zip(row, panels):
            top = np.percentile(volume[head], 95)
            ax.imshow(cut(volume), cmap='gray', origin='lower', vmin=0, vmax=top)
            ax.set_title(f'{title}\nshown 0 to {top:.3g}')
            ax.axis('off')
    fig.suptitle(f'Step 2, slice {z} of axis {axis}')
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    plt.show()


# ===========================================================================
# Step 3: the two cuts
# ===========================================================================

def _two_class_means(values, tol=1e-4):
    """Mean of the lower and of the upper class of the values (the intermeans split)."""
    level = float(values.mean())
    low = high = level
    for _ in range(200):
        below, above = values[values <= level], values[values > level]
        if below.size == 0 or above.size == 0:
            break
        low, high = float(below.mean()), float(above.mean())
        if abs(0.5 * (low + high) - level) < tol:
            break
        level = 0.5 * (low + high)
    return low, high


def two_cuts(ratio, head):
    """Step 3.  The lower cut and the split, measured from this scan.

    The edge ratio inside the head is clipped at its 95th percentile and its logarithm is
    split into two classes with the two-class rule.  The mean of the low class is the
    lower cut (thin walls); the level halfway between the two class means is the split (walls).
    """
    r = ratio[head]
    r = r[r > 0]
    logs = np.log(np.clip(r, None, np.percentile(r, 95)))[::4].astype(float)
    low, high = _two_class_means(logs)
    return float(np.exp(low)), float(np.exp(0.5 * (low + high)))


def plot_step3(ratios, head, axis=2, save=None):
    """Middle slice of step 3 for every edge ratio in ``ratios`` (a dict: name -> ratio), one row each.

    Per row: the edge ratio, the histogram of its logarithm with the two class means and the two cuts,
    and what each cut selects (black = wall).  Returns a dict: name -> (lower_cut, split).
    """
    z = head.shape[axis] // 2
    cut = lambda volume: np.take(volume, z, axis=axis).T
    cuts = {}
    fig, axes = plt.subplots(len(ratios), 4, figsize=(24, 7 * len(ratios)), squeeze=False)
    for row, (name, ratio) in zip(axes, ratios.items()):
        lower_cut, split = cuts[name] = two_cuts(ratio, head)
        inside = ratio[head]
        positive = inside[inside > 0]
        top = np.percentile(positive, 95)
        logs = np.log(np.clip(positive, None, top))[::4].astype(float)
        low, high = _two_class_means(logs)

        row[0].imshow(cut(ratio), cmap='gray', origin='lower', vmin=0, vmax=top)
        row[0].set_title(f'edge ratio: W / ({name})\nshown 0 to {top:.3g}')

        row[1].hist(logs, bins=200, color='0.6')
        row[1].axvline(low, color='tab:blue', label=f'low class mean = lower cut: {lower_cut:.3g}')
        row[1].axvline(0.5 * (low + high), color='tab:red', label=f'midpoint = split: {split:.3g}')
        row[1].axvline(high, color='tab:green', label=f'high class mean: {np.exp(high):.3g}')
        row[1].set_title('log of the edge ratio inside the head, clipped at its 95th percentile')
        row[1].set_xlabel('log(edge ratio)')
        row[1].legend(loc='upper left')

        thin, wall = 100 * (inside < lower_cut).mean(), 100 * (inside < split).mean()
        row[2].imshow(cut(ratio >= lower_cut), cmap='gray', origin='lower')
        row[2].set_title(f'lower cut: ratio < {lower_cut:.3g} is thin wall (black)\n{thin:.0f}% of the head')
        row[3].imshow(cut(ratio >= split), cmap='gray', origin='lower')
        row[3].set_title(f'split: ratio < {split:.3g} is wall (black)\n{wall:.0f}% of the head')
        for ax in (row[0], row[2], row[3]):
            ax.axis('off')
    fig.suptitle(f'Step 3, slice {z} of axis {axis}')
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=110)
    plt.show()
    return cuts


# ===========================================================================
# Step 4: the closure
# ===========================================================================

def poisson_neumann(div):
    """The zero-mean w whose 7-point Laplacian is ``div``, with zero slope at the borders (one DCT)."""
    div = np.asarray(div, dtype=np.float64)
    eigen = np.zeros(div.shape)
    for axis, n in enumerate(div.shape):
        shape = [1] * div.ndim
        shape[axis] = n
        eigen = eigen + (2.0 * np.cos(np.pi * np.arange(n) / n) - 2.0).reshape(shape)
    eigen.flat[0] = 1.0
    spectrum = dctn(div, type=2, norm="ortho") / eigen
    spectrum.flat[0] = 0.0
    return idctn(spectrum, type=2, norm="ortho")


def tissue_map(wall, sigma=1.0):
    """1 in tissue and 0 on walls: one minus the wall evidence (clipped to 0..1), blurred by sigma voxels."""
    wall = np.clip(np.asarray(wall, dtype=np.float32), 0.0, 1.0)
    return 1.0 - (gaussian_filter(wall, sigma) if sigma > 0 else wall)


def _drop_potential(p, outward, skip):
    """Least-squares potential of the gradient of p, kept where p falls going outward.

    outward(axis) returns, for every voxel, the component along that axis of a
    vector that points outward from it.
    """
    grad = np.zeros((3,) + p.shape, dtype=np.float32)            # forward differences
    grad[0, :-1], grad[1, :, :-1], grad[2, :, :, :-1] = np.diff(p, axis=0), np.diff(p, axis=1), np.diff(p, axis=2)
    along = np.zeros(p.shape, dtype=np.float32)                  # gradient . outward vector
    for axis in range(3):
        along += grad[axis] * outward(axis)
    keep = along < 0
    if skip is not None:
        keep &= ~np.asarray(skip, dtype=bool)
    if not keep.any():
        raise ValueError("no walls: the tissue map never drops going outward")
    grad *= keep
    div = np.zeros(p.shape)                                      # backward differences: the adjoint of the gradient
    for axis in range(3):
        div += grad[axis]
        tail = [slice(None)] * 3
        head = [slice(None)] * 3
        tail[axis], head[axis] = slice(1, None), slice(None, -1)
        div[tuple(tail)] -= grad[axis][tuple(head)]
    return poisson_neumann(div)


def _position(shape, axis):
    """Voxel index along one axis, shaped to broadcast over the volume."""
    form = [1, 1, 1]
    form[axis] = shape[axis]
    return np.arange(shape[axis], dtype=np.float32).reshape(form)


def air_drop_potential(p, air, skip=None):
    """Potential that is 0 in the air and rises by every drop of p met on the way in.  It needs no inside point.

    p    : (I, J, K) tissue map, 1 = tissue, 0 = wall
    air  : (I, J, K) bool, a region known to lie outside the head; "outward" is toward its nearest voxel
    skip : optional (I, J, K) bool, drops there are not counted (the skin, for example)
    """
    p = np.asarray(p, dtype=np.float32)
    air = np.asarray(air, dtype=bool)
    if not air.any():
        raise ValueError("the air region is empty: the head mask covers the whole volume")
    nearest = distance_transform_edt(~air, return_distances=False, return_indices=True)
    w = _drop_potential(p, lambda axis: nearest[axis] - _position(p.shape, axis), skip)
    return (w - np.median(w[air])).astype(np.float32)


def outward_drop_potential(p, core, skip=None):
    """Potential that is 1 in the core and falls by every drop of p met on the way out.

    p    : (I, J, K) tissue map, 1 = tissue, 0 = wall
    core : (I, J, K) bool, a region inside the brain; "outward" is away from its nearest voxel
    skip : optional (I, J, K) bool, drops there are not counted (the skin, for example)
    """
    p = np.asarray(p, dtype=np.float32)
    core = np.asarray(core, dtype=bool)
    nearest = distance_transform_edt(~core, return_distances=False, return_indices=True)
    w = _drop_potential(p, lambda axis: _position(p.shape, axis) - nearest[axis], skip)   # zero inside the core
    return (w - np.median(w[core]) + 1.0).astype(np.float32)


def _piece_of(region, core):
    """The connected piece of ``region`` that holds most of the core (empty if they do not meet)."""
    pieces, _ = label(region)
    shared = np.bincount(pieces[core], minlength=2)
    shared[0] = 0
    return pieces == shared.argmax() if shared.any() else np.zeros(region.shape, dtype=bool)


def two_class_level(values, tol=1e-4):
    """Level halfway between the inside and the outside values of the potential (values clipped to 0..1)."""
    low, high = _two_class_means(np.clip(np.asarray(values, dtype=np.float64).ravel(), 0.0, 1.0), tol)
    return 0.5 * (low + high)


def first_core(w, tissue, shrink=2.0, deep=CORE_DEPTH, step=0.5):
    """The clearly-inside part of an air potential: the region the passes start from.

    The largest piece of {w > level} is what the potential would give as it is.
    The part of it at or above its own mean (over the tissue voxels) is clearly
    inside; that is shrunk by ``shrink`` voxels, so it stands clear of the walls.
    The depth level is then raised from ``shrink`` in steps, and wherever the piece
    splits the larger part is kept, up to ``deep`` times the greatest depth of the
    piece kept (this drops the neck).  The core is the shrunk region within
    (that level - shrink) of the piece.
    """
    first = _largest(w > two_class_level(w[tissue]))
    inside = first & tissue
    if not inside.any():
        return inside
    clear = first & (w >= w[inside].mean())
    depth = distance_transform_edt(clear)
    piece = _largest(depth > shrink)
    if deep is None or not piece.any():                              # deep=None: the old core, as in outward_drop_best.py
        return piece
    level = shrink
    while level + step <= deep * float(depth[piece].max()):
        level += step
        piece = _largest(piece & (depth > level))
    if level <= shrink:
        return piece
    near = distance_transform_edt(~piece) <= level - shrink
    return _piece_of((depth > shrink) & near, piece)


def _block_mean(volume, f):
    """Mean over f x f x f blocks (the volume is padded by its edge values to a multiple of f)."""
    volume = np.asarray(volume, dtype=np.float32)
    if f == 1:
        return volume
    volume = np.pad(volume, [(0, -n % f) for n in volume.shape], mode="edge")
    i, j, k = (n // f for n in volume.shape)
    return volume.reshape(i, f, j, f, k, f).mean(axis=(1, 3, 5))


def _fill_slices(mask):
    """Fill the holes of every slice along the last axis (in place)."""
    for z in range(mask.shape[2]):
        if mask[:, :, z].any():
            mask[:, :, z] = binary_fill_holes(mask[:, :, z])
    return mask


def closure(wall, head, sigma=1.0, passes=10, shrink=2.0, skin=3.0, deep=CORE_DEPTH):
    """Step 4.  The seedless outward-drop closure of outward_drop.py, on blocks.

    It returns the mask (the potential above its two-class level, the piece holding the core,
    holes filled per slice) and the inner core, both on the block grid.
    """
    p = tissue_map(_block_mean(wall, BLOCK), sigma)
    air = _block_mean(head, BLOCK) <= 0.5
    skip = distance_transform_edt(~air) <= skin
    tissue = (p > 0.5) & ~skip
    w = air_drop_potential(p, air, skip)
    core = first_core(w, tissue, shrink, deep)
    if not core.any():
        raise ValueError('nothing is enclosed')
    for k in range(passes):
        w = outward_drop_potential(p, core, skip)
        if k == passes - 1:
            break
        sure = 0.5 * (1.0 + two_class_level(w[tissue]))
        sure = _piece_of(w > sure, core)
        grown = core | _piece_of(distance_transform_edt(sure) > shrink, core)
        if grown.sum() < 1.005 * core.sum():
            break
        core = grown
    level = float(two_class_level(w[tissue]))
    return _fill_slices(_piece_of(w > level, core)), core


def closure_steps(wall, head, sigma=1.0, passes=10, shrink=2.0, skin=3.0, deep=CORE_DEPTH):
    """The lines of closure, keeping everything it computes on the way (all on the block grid).

    Returns a dict: p, air, skip, w_air, first_core, w, level, core, mask, passes.
    """
    p = tissue_map(_block_mean(wall, BLOCK), sigma)
    air = _block_mean(head, BLOCK) <= 0.5
    skip = distance_transform_edt(~air) <= skin
    tissue = (p > 0.5) & ~skip
    w_air = air_drop_potential(p, air, skip)
    first = first_core(w_air, tissue, shrink, deep)
    if not first.any():
        raise ValueError('nothing is enclosed')
    core = first
    for k in range(passes):
        w = outward_drop_potential(p, core, skip)
        if k == passes - 1:
            break
        sure = 0.5 * (1.0 + two_class_level(w[tissue]))
        sure = _piece_of(w > sure, core)
        grown = core | _piece_of(distance_transform_edt(sure) > shrink, core)
        if grown.sum() < 1.005 * core.sum():
            break
        core = grown
    level = float(two_class_level(w[tissue]))
    mask = _fill_slices(_piece_of(w > level, core))
    return dict(p=p, air=air, skip=skip, w_air=w_air, first_core=first, w=w, level=level, core=core, mask=mask, passes=k + 1)


def plot_step4(walls, head, data, axis=2, save=None):
    """Middle slice of step 4 for every wall in ``walls`` (a dict: name -> wall, bool), one row each.

    Everything is on the block grid.  Per row: the tissue map, the air potential with the first core,
    the outward potential of the last pass with the final core, the mask, and the mask on the scan.
    Returns a dict: name -> the dict of closure_steps.
    """
    scan = _block_mean(np.asarray(data, dtype='f8'), BLOCK)
    z = scan.shape[axis] // 2
    cut = lambda volume: np.take(volume, z, axis=axis).T

    def outline(ax, region, color):
        if cut(region).any():
            ax.contour(cut(region).astype(float), [0.5], colors=color, linewidths=1)

    results = {}
    fig, axes = plt.subplots(len(walls), 5, figsize=(30, 8 * len(walls)), squeeze=False)
    for row, (name, wall) in zip(axes, walls.items()):
        s = results[name] = closure_steps(wall, head)

        row[0].imshow(cut(s['p']), cmap='gray', origin='lower', vmin=0, vmax=1)
        outline(row[0], s['air'], 'yellow')
        outline(row[0], s['skip'], 'cyan')
        row[0].set_title(f'{name}: tissue map (black = wall)\nyellow: air, cyan: end of the skin (not counted)')

        row[1].imshow(cut(s['w_air']), cmap='gray', origin='lower', vmin=0, vmax=np.percentile(s['w_air'][~s['air']], 99.5))
        outline(row[1], s['first_core'], 'red')
        row[1].set_title('air potential: 0 in the air, rises at every wall\nred: first core (if it reaches this slice)')

        row[2].imshow(cut(s['w']), cmap='gray', origin='lower', vmin=0, vmax=1)
        outline(row[2], s['core'], 'red')
        row[2].set_title(f'outward potential, pass {s["passes"]}: 1 in the core, falls at every wall\nred: inner core')

        row[3].imshow(cut(s['mask']), cmap='gray', origin='lower')
        row[3].set_title(f'mask: potential > {s["level"]:.2f},\nthe piece with the core, holes filled')

        row[4].imshow(cut(scan), cmap='gray', origin='lower', vmin=0, vmax=np.percentile(scan, 99.5))
        outline(row[4], s['mask'], 'red')
        outline(row[4], s['core'], 'yellow')
        row[4].set_title('on the scan\nred: mask, yellow: inner core')
        for ax in row:
            ax.axis('off')
    fig.suptitle(f'Step 4, block slice {z} of axis {axis} (blocks of {BLOCK} voxels)')
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=100)
    plt.show()
    return results


# ===========================================================================
# Saving the outputs as NIfTI
# ===========================================================================

def _upsample(small, shape):
    """Block grid back to the grid of the scan."""
    big = small
    for axis in range(3):
        big = np.repeat(big, BLOCK, axis=axis)
    return np.ascontiguousarray(big[:shape[0], :shape[1], :shape[2]])


def save_volume(folder, name, volume, affine):
    """Write one volume on the grid of the scan to folder/name.nii.gz: masks as uint8, everything else as float32."""
    volume = np.asarray(volume)
    volume = volume.astype(np.uint8) if volume.dtype == bool else volume.astype(np.float32)
    path = os.path.join(folder, name + '.nii.gz')
    save_nifti(path, volume, affine)
    print('wrote', path)




def berserker_pot(potential_var, potential_std, theta=120, enh = 3.0):
    X_var = prepare_data_3d(potential_var, affine, perc=(0, 100), mult=300, enh=enh)
    Ivol, Jvol, Kvol, W_var = X_to_many_3D(X_var, potential_var.shape)

    X_std = prepare_data_3d(potential_std, affine, perc=(0, 100), mult=300, enh=enh)
    Ivol_std, Jvol_std, Kvol_std, W_std = X_to_many_3D(X_std, potential_std.shape)

    W_var = np.ascontiguousarray(W_var, dtype='f8')
    W_std = np.ascontiguousarray(W_std, dtype='f8')

    data_labels_var, centroids_var, centroids_im_var, centroids_median_im_var = berserker2_to_3D_plus_extra(X_var, W_var, theta)
    data_labels_std, centroids_std, centroids_im_std, centroids_median_im_std = berserker2_to_3D_plus_extra(X_std, W_std, theta)

    return data_labels_var, centroids_var, centroids_im_var, centroids_median_im_var, data_labels_std, centroids_std, centroids_im_std, centroids_median_im_std


def plot_berserker(results, slices=None, n_slices=5, axis=(2, 1, 0), save=None):
    """Several slices of the berserker results in every view: one figure per measure and per view.

    results  : the tuple of eight that berserker_pot returns (variance / mean first, then std / mean)
    axis     : the views to draw, each given as the axis the slices are taken along: one number or several.
               By default all three, 2, 1 and 0.
    slices   : slice numbers.  A list is used for every view; a dict {axis: list} gives each view its own.
               By default n_slices per view, evenly spaced from 20% to 80% of the volume along that axis.
    Rows     : the cluster labels (one random colour per cluster), the centroid image (every voxel shows the value
               of the centroid of its cluster) and the centroid image after the median filter.  A cluster has the
               same colour in every view, and the two centroid rows share one grey scale over all slices and views.
    save     : a path such as 'outputs/berserker.png'; the figures are written as ..._var_mean_axis2.png,
               ..._var_mean_axis1.png, ... one per measure and view
    """
    views = [int(axis)] if np.isscalar(axis) else [int(a) for a in axis]
    measures = (('variance / mean', 'var_mean', results[0:4]), ('std / mean', 'std_mean', results[4:8]))
    for name, short, (labels, centroids, centroids_im, centroids_median_im) in measures:
        labels = np.asarray(labels)
        index = labels.astype(np.int64)
        index -= index.min()                                             # labels as 0, 1, 2, ... (a -1 for "outside" becomes 0)
        colours = np.random.default_rng(0).random((int(index.max()) + 1, 3))
        low, high = float(np.min(centroids_im)), float(np.max(centroids_im))

        for view in views:
            chosen = slices.get(view) if isinstance(slices, dict) else slices
            if chosen is None:
                chosen = [round(f * (labels.shape[view] - 1)) for f in np.linspace(0.2, 0.8, n_slices)]
            chosen = [int(z) for z in chosen]
            cut = lambda volume, z: np.take(volume, z, axis=view).T

            # the pictures of this view are `across` voxels wide and `up` voxels high: the figure keeps that shape
            across, up = [n for a, n in enumerate(labels.shape) if a != view]
            height = 3 * 3.6 * up / across + 1.2
            scale = min(1.0, 12.0 / height)
            fig, axes = plt.subplots(3, len(chosen), figsize=(scale * 3.6 * len(chosen), scale * height), squeeze=False)
            for column, z in enumerate(chosen):
                axes[0, column].imshow(np.transpose(colours[np.take(index, z, axis=view)], (1, 0, 2)), origin='lower')
                axes[1, column].imshow(cut(centroids_im, z), cmap='gray', origin='lower', vmin=low, vmax=high)
                axes[2, column].imshow(cut(centroids_median_im, z), cmap='gray', origin='lower', vmin=low, vmax=high)
                axes[0, column].set_title(f'slice {z}')
            for ax, text in zip(axes[:, 0], ('cluster labels', 'centroid image', 'centroid image, median filter')):
                ax.set_ylabel(text)
            for ax in axes.ravel():
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(f'Berserker on the {name} potential: {len(centroids)} clusters, slices along axis {view}\n'
                         f'grey scale of the centroid images: {low:.3g} to {high:.3g}')
            fig.tight_layout()
            if save:
                root, extension = os.path.splitext(save)
                fig.savefig(f'{root}_{short}_axis{view}{extension or ".png"}', dpi=110)
    plt.show()


if __name__ == '__main__':


    # ===========================================================================
    # Run steps 1 to 4 on one scan (each plot opens a window; close it to go on)
    # ===========================================================================

    input_path = r'/home/elef/Data/T1_from_Jasmine/S06_T1w_MPRAGE_FreeSurfer_0.8iso_7_T1w_MPRAGE_FreeSurfer_0.8iso_20191021131954_7.nii.gz'
    output_dir = r'/home/elef/Data/T1_from_Jasmine/outputs/testing_steps'          # the NIfTI files of every step go here
    SHORT = {'variance / mean': 'var_mean', 'std / mean': 'std_mean'}      # the two measures, as they appear in file names

    data, affine = load_nifti(input_path)
    os.makedirs(output_dir, exist_ok=True)

    # step 1: the head mask
    head, first_threshold, second_threshold = plot_step1(data)
    print(f'1 head mask: thresholds {first_threshold:.0f} and {second_threshold:.0f}')
    save_volume(output_dir, 'step1_head_mask', head, affine)

    # step 2: the two edge ratios
    step2 = edge_ratios(np.asarray(data, dtype='f8') * head)
    plot_step2(step2, head)
    ratios = {'variance / mean': step2['ratio_var'], 'std / mean': step2['ratio_std']}
    save_volume(output_dir, 'step2_W', step2['W'], affine)
    for short in SHORT.values():
        save_volume(output_dir, f'step2_cv_blur_{short}', step2[short], affine)
        save_volume(output_dir, f'step2_edge_ratio_{short}', step2['ratio_' + short[:3]], affine)

    # step 3: the two cuts of each edge ratio
    cuts = plot_step3(ratios, head)
    for name, (lower_cut, split) in cuts.items():
        print(f'3 two cuts, {name}: lower cut {lower_cut:.4g}, split {split:.4g}')
        # the masks are kept inside the head (outside it the edge ratio is 0, so everything there is below the cuts)
        save_volume(output_dir, f'step3_thin_wall_{SHORT[name]}', (ratios[name] < lower_cut) & head, affine)
        save_volume(output_dir, f'step3_wall_{SHORT[name]}', (ratios[name] < split) & head, affine)

    # step 4: the closure, from the walls of each edge ratio (the ratio below its split)
    walls = {name: ratio < cuts[name][1] for name, ratio in ratios.items()}
    step4 = plot_step4(walls, head, data)
    for name, s in step4.items():
        print(f'4 closure, {name}: mask {int(s["mask"].sum())} blocks, inner core {int(s["core"].sum())} blocks')
        # step 4 works on blocks: every volume is repeated back to the grid of the scan before it is written
        for key, label_ in (('p', 'tissue_map'), ('w_air', 'air_potential'), ('first_core', 'first_core'),
                            ('w', 'outward_potential'), ('core', 'inner_core'), ('mask', 'mask')):
            save_volume(output_dir, f'step4_{label_}_{SHORT[name]}', _upsample(s[key], data.shape), affine)


    # ===========================================================================
    # Berserker on the outward potential of step 4, for each measure
    # ===========================================================================

    # the potentials are on blocks: they are repeated back to the grid of the scan, which is the grid of ``affine``
    potential_var = _upsample(step4['variance / mean']['w'], data.shape)
    potential_std = _upsample(step4['std / mean']['w'], data.shape)
    results = berserker_pot(potential_var, potential_std)
    print(f'berserker: {len(results[1])} clusters (variance / mean), {len(results[5])} clusters (std / mean)')
    plot_berserker(results, save=os.path.join(output_dir, 'berserker.png'))

