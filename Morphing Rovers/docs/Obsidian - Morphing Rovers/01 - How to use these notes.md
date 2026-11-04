---
type: guide
tags:
  - rovers/guide
---

# How to use this notebook

[[00 - Start here|Open the project home page]]

## Open it
In Obsidian, open another vault, choose **Open folder as vault**, and select
this folder: `Obsidian - Morphing Rovers`.

Alternatively, copy its contents to the root of an existing vault. Copy the
folders and attachments too. Canvas paths assume these folders are at the root.

## Try this route first
1. Open [[00 - Start here]].
2. Follow [[09 - Predictive teacher validation]] and inspect the embedded routes.
3. Follow [[Predictive steering]] to read the calculation behind that experiment.
4. Open **Backlinks** for the concept: it shows the notes that refer to it.
5. Open [[Project map.canvas]] to see the connected project visually.
6. Open [[Experiment register.base]] to browse experiment properties as a table.

In editing mode, hold **Ctrl** while clicking an internal link.
In reading view, click normally.

## Make a meaningful connection
Write this in an experiment:

```md
The copying error fell, but the fresh journey got worse.
See [[Imitation learning and loss]].
```

The double brackets link to the concept. That concept's Backlinks automatically
show this experiment. Use links where you would actually want to move between ideas.

Different display text uses a vertical bar:

```md
[[Predictive steering|how the suggested turn is calculated]]
```

## Reuse a section
An exclamation mark embeds content from another note:

```md
![[09 - Predictive teacher validation#Precise local results]]
```

It updates when the original section changes. Images use the same mechanism:

```md
![[teacher_all_scenarios.png|900]]
```

## Make the table update
Experiment properties store method, platform, status, and scores. The register
reads those properties. New notes with the `rovers/experiment` tag appear there.

Update a note's properties when results arrive. Its row updates too.
Blank numerical values mean no aggregate score was recorded, not zero.

The table includes diagnostics and saved-network searches. Check **What was
tested** and **Coverage** before comparing scores.

## Use Canvas and Graph
[[Project map.canvas]] is an arranged explanation with labeled arrows.
For the graph, open the Command palette and search for **Graph view**.
A note's local graph focuses on its neighbors.

Canvas arrows explain relationships visually. Markdown links in the notes
provide the navigable connections and backlinks.

## Add a new experiment
Enable **Templates** under Settings → Core plugins and set the template folder
to `Templates`. Create a note under `Experiments` and use **Templates: Insert
template** from the Command palette.

This notebook uses core features: Backlinks, Canvas, Bases, Search, Templates.
Enable a feature under Core plugins if it is currently disabled.

## Keep your explanations
Use [[02 - Learning questions]] to test recall and write your own explanations.
The original combined note remains in [[Original experiment log]].

## Official help
- [Internal links](https://obsidian.md/help/links)
- [Backlinks](https://obsidian.md/help/plugins/backlinks)
- [Bases](https://obsidian.md/help/bases/syntax)
- [Canvas](https://obsidian.md/help/plugins/canvas)
- [Embedding files and sections](https://obsidian.md/help/embeds)
- [Live searches](https://obsidian.md/help/plugins/search)
