# Maintaining the paper archive

## Filing a paper

Set `topic` in the article frontmatter to place it on one of the six category pages. The category determines the paper colour, the link beside the title and the shelf count. Use `tags` for narrower subjects like JEPA and graph learning that can span categories. The existing `category` field describes the editorial format, such as a tutorial or a paper.

The labels, descriptions, colours and illustration paths live in `src/lib/topics.ts`. Adding a key to `TOPICS` makes it available in the content schema. Give at least one entry that topic for its shelf link and page to appear. Adjust the shelf grid in `src/components/CategoryShelf.astro` if the number of categories changes.

Set `announce: false` on archive additions to skip automatic Threads and Discord posts. Manual announcements remain available.

## Choosing the date

Use the first version of the primary source. For arXiv, read the date next to v1 in the submission history. The identifier and the latest PDF can both show a different month. For a roundup, the first linked paper sets the date. A later conference or journal edition can still be the best PDF to read.

- DAVIS uses its [first preprint](https://arxiv.org/abs/2410.09252) and links the [conference edition](https://aclanthology.org/2025.findings-emnlp.895/).
- The self-play article uses the [publication date of AlphaGo Zero](https://www.nature.com/articles/nature24270).
- AlphaGenome uses the [bioRxiv version history](https://api.biorxiv.org/details/biorxiv/10.1101/2025.06.25.661532).
- DreamZero uses the date printed on the [project paper](https://dreamzero0.github.io/DreamZero.pdf).
- The molten tin article uses the [publisher’s online date](https://api.crossref.org/works/10.1515/aot-2017-0029). The privacy survey uses the [first ePrint submission](https://eprint.iacr.org/2026/105).
- The Adam, MODEL1 and Rubin entries cover a [blog post](https://sifal.social/posts/The-Epsilon-Trap-When-Adam-Stops-Being-Adam/), a [public code discovery](https://pandaily.com/deep-seek-s-new-model-emerges-model-1-code-hints-at-a-new-architecture-possible-february-release) and a [platform launch](https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer). Their dates follow those events.
- The Asahi m1n1 and control theory essays retain their editorial dates because neither covers a single paper release.

## Worked examples

A paper can export an `experiment` from its simulation module and render `<PaperExperiment model={experiment} />`. The MDX walkthrough selects the same calculation with `executor="paper-example"` and passes the simulation name and starting value in `initialState`. The three steps show the inputs, the intermediate calculation and the two results. See `src/content/ideas/erp-jepa.mdx` and `src/components/react/simulations/ErpJepaSimulation.tsx` for a complete example.

## PaperLens cover prompts
Generated with the built-in image generator. Each prompt starts with the following direction and ends with the scene for its file.

Use case: illustration-story. A 4:3 landscape cover for a research journal. Minimalist surreal editorial illustration, bold black ink silhouettes and fine stipple on off-white paper, strict black and white, high contrast, subtle photographic grain. Restrained composition with generous negative space. Edge-to-edge field, no border, no typography, no lettering or symbols, no logos or watermark. One readable visual metaphor:

- `public/covers/erp-jepa.jpg` — A small rubber stamp hitting an unprinted sheet above the waterline, with a much larger submerged warehouse of stacked crates directly beneath the stamp.
- `public/covers/daoql.jpg` — A railway switch sends a single row of black dominoes into two possible futures, one row upright and the other toppling.
- `public/covers/gavel.jpg` — A mechanical gripper poised over a locked cabinet with a dotted route leading to a key hidden beneath a cup.
- `public/covers/kumorfm-2.jpg` — A tall stack of gridded ledger pages suspended in the air with a single needle and a dark thread stitching corresponding cells across the stack.
- `public/covers/tabular-jepa.jpg` — A blank square cut out of a printed checkerboard casts the shadow of a three-dimensional cube.
- `public/covers/graph-jepa.jpg` — A constellation of ink dots connected by fine threads with one missing cluster floating just above its circular cutout.
- `public/covers/arigraph.jpg` — A black house key whose bow contains a tiny detailed floorplan of the rooms it has visited.
- `public/covers/davis.jpg` — A magnifying glass focussing on one footprint in overlapping trails of footprints, framed by the shape of an hourglass.
- `public/covers/ontoekg.jpg` — A single elegant branching tree whose leaves are folded blank paper documents and whose roots sort into precise parallel lines.
- `public/covers/plurel.jpg` — A seed in cross section growing into a delicate branching network of tiny empty grid-like tables.
- `public/covers/v-jepa-2.jpg` — A robot arm with three ghosted positions reaching toward one pear, its cast shadow a strip of photographic film.
- `public/covers/v-jepa-2-1.jpg` — A tiny metal pincer precisely aligning with a single stippled point on the edge of a striped sphere, magnified by a round optical lens.
- `public/covers/lejepa.jpg` — A dense round cloud of hundreds of tiny points suspended in light, projecting a perfect bell-shaped shadow on the floor.
- `public/covers/levjepa.jpg` — A galloping horse on a filmstrip, its silhouette breaking up into scattered square tiles which still suggest the full motion.
- `public/covers/h-jepa.jpg` — An overhead maze within a larger maze, one winding thread tracing a path through three concentric scales.
- `public/covers/jepa-vla.jpg` — A two-finger mechanical hand braiding two ribbons, one a filmstrip, the other plain black, into a single rope.
- `public/covers/td-jepa.jpg` — A row of stepping stones across black water, each stone fading a little further away, a white bird in mid-hop.
- `public/covers/jepa-sim.jpg` — The minimalist silhouette of a car on a twisting black road whose sides dissolve into a sparse point cloud at the vanishing point.
- `public/covers/vl-jepa.jpg` — An eye watching a flying bird, with one small empty speech bubble taking the shape of the bird in flight.
- `public/covers/jepa-reasoner.jpg` — Two stacked winding ribbons, a continuous smooth curve above and a staccato trail of small squares below, a single plumb line between them.
- `public/covers/ui-jepa.jpg` — A single fingertip touching a blank black phone, with its previous touches leaving a trail of concentric ripples like rings on water.
- `public/categories/security.jpg` — A solid black padlock with a keyhole that opens onto an unexpected second tiny keyhole inside. Isolate the bold silhouette in the centre on a pure white paper field.
- `public/categories/chips.jpg` — A single isometric microprocessor with a miniature futuristic city rising from its silicon die, pins project outwards. Centre the fully visible object against a pure white paper field.
