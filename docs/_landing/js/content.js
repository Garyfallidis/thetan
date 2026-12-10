// Algorithm copy for the homepage. Every claim is from the Thetan paper (under review).
// The page's static text (index.html) is the TS entry; site.js swaps in the rest.

export const ALGS = [
  {
    id: "TS",
    name: "Thetan Sequential",
    short: "Sequential",
    theta: { min: 1.5, max: 6, value: 3.6, step: 0.1 },
    headline: ["One distance in.", "Every cluster out."],
    lede: "visits each point once. It joins the nearest centroid closer than θ, or opens a new cluster. Online, streaming-friendly, and the primitive the rest of the family is built on.",
    facts: [["Passes", "1"], ["K", "inferred"], ["Memory", "O(n + Kd)"]],
    steps: [
      { title: "Shuffle the data", body: "Draw one random permutation of the points." },
      { title: "Read each point once", body: "A point joins the nearest centroid if it is closer than θ, and that centroid's running mean moves toward it. Otherwise the point opens a new cluster." },
    ],
    note: "Fast and online, but order-sensitive: centroids are still moving while the pass runs, so an early point can open a cluster between two true groups. The hatched territories and hollow markers in the figure are those mistakes. Thetan Berserker exists to remove them.",
    code: [
      "for x in shuffle(X):",
      "    μ ← nearest centroid",
      "    if ‖x − μ‖ < θ: join μ, update its mean",
      "    else:           open a new cluster at x",
    ],
  },
  {
    id: "TB",
    name: "Thetan Berserker",
    short: "Berserker",
    theta: { min: 1.5, max: 6, value: 3.6, step: 0.1 },
    headline: ["Two passes.", "It corrects itself."],
    lede: "cleans up its first pass, then puts the surviving centroids in front of a fresh shuffle, so they claim their territory before any point arrives. Order-robust, with K inferred.",
    facts: [["Passes", "2"], ["K", "inferred"], ["Memory", "O(n + Kd)"]],
    steps: [
      { title: "Pass 1: Thetan Sequential", body: "One fast, order-sensitive pass over a random permutation of the data." },
      { title: "Clean up with TS on the centroids", body: "Centroids within θ of each other land in one group. The oldest is kept. The rest are spurious and deleted, and their points move to the nearest survivor." },
      { title: "Pass 2: prepend, then re-shuffle", body: "The cleaned centroids are placed in front of a fresh permutation. Each point is now compared with near-final centroids instead of whichever points happened to come first." },
      { title: "A last cleanup, and stop", body: "It removes the few spurious centroids that outliers create. Two passes suffice: running up to 14 iterations adds nothing to NMI (paper, Fig. 8B)." },
    ],
    code: [
      "M₁ ← TS(shuffle(X), θ)",
      "M₂ ← M₁ \\ spurious(TS(M₁, θ))",
      "M₃ ← TS(M₂ ∪ shuffle(X), θ)     # centroids first",
      "M⋆ ← M₃ \\ spurious(TS(M₃, θ))",
      "λ⋆ ← reassign(X, M⋆)",
    ],
  },
  {
    id: "TSR",
    name: "TS Randomized",
    theta: { min: 1.5, max: 6, value: 3.6, step: 0.1 },
    headline: ["Ten orders.", "One consensus."],
    lede: "runs Thetan Sequential over several shuffles, ten by default, then clusters every centroid it found and reassigns the points. The small marks in the figure are the centroids from each shuffle.",
    facts: [["Shuffles", "10"], ["K", "inferred"], ["Built on", "TS"]],
    steps: [
      { title: "Run TS over several shuffles", body: "Ten random orders by default. Each one gives a slightly different set of centroids." },
      { title: "Cluster all the centroids together", body: "TS runs once more, on the pooled centroids, and the order-specific disagreements collapse into one consensus set." },
      { title: "Reassign", body: "Every point moves to its nearest consensus centroid." },
    ],
    code: [
      "C ← ∅",
      "repeat 10×:  C ← C ∪ TS(shuffle(X), θ)",
      "M⋆ ← TS(C, θ)",
      "λ⋆ ← reassign(X, M⋆)",
    ],
  },
  {
    id: "TBK",
    name: "TB → KMeans",
    theta: { min: 1.5, max: 6, value: 3.6, step: 0.1 },
    headline: ["KMeans,", "started from TB."],
    lede: "seeds KMeans with the centroids of Thetan Berserker's K largest clusters, so KMeans starts from TB's answer instead of a random initialisation.",
    facts: [["Seeds", "TB centroids"], ["Then", "KMeans"], ["Built on", "TB"]],
    steps: [
      { title: "Run Thetan Berserker", body: "TB returns centroids and a cluster for every point." },
      { title: "Seed KMeans with the K largest", body: "The centroids of TB's K largest clusters become KMeans' starting points. The small marks in the figure are those seeds; the triangles are where KMeans settles." },
    ],
    code: [
      "M, λ ← TB(X, θ)",
      "S ← centroids of the K largest clusters in λ",
      "M⋆, λ⋆ ← KMeans(X, init = S)",
    ],
  },
  {
    id: "TBSCAN",
    name: "TB → DBSCAN",
    theta: { min: 0.6, max: 2.2, value: 1, step: 0.05 },
    headline: ["Spirals,", "not just blobs."],
    lede: "links Thetan Berserker's centroids by density, DBSCAN-style, so non-linear shapes survive. Up to 5,000× faster than DBSCAN on 375k-point spirals (paper).",
    facts: [["Shapes", "non-linear"], ["vs DBSCAN", "up to 5,000×"], ["Built on", "TB"]],
    steps: [
      { title: "Compress with Thetan Berserker", body: "With a small θ, TB summarises each arm as a chain of centroids, far fewer than the points." },
      { title: "Link centroids by density", body: "DBSCAN runs on the centroids rather than the raw data. Connected chains become clusters, which is how the two spiral arms stay apart." },
    ],
    code: [
      "M, λ ← TB(X, θ)           # small θ",
      "G ← DBSCAN(M)             # link centroids",
      "λ⋆ ← G[λ]",
    ],
  },
];
