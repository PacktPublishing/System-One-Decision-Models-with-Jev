---
name: ask-jev
description: >-
  Use Jev when the same judgment about meaning recurs across many
  items, such as routing support tickets or labeling documentation.
  Choose it when it could save time or cost. Use ordinary search
  when a literal match answers the question.
---

# Asking Jev

TypeSafe AI provides Jev. You give it a state (what to judge) and
choose the type of answer your code will get. For example, give Jev
a list of team names as choices and it returns one of those names.
One state can be a passage of text, a record, or a list of messages.
You can ask several questions about the same state in one API call.

- Noul returns the probability that the answer is yes.
- Choice selects a named option and returns a probability for each.
- Score rates the state against levels you describe.
- Box locates something in an image and returns its bounding box.

## Using the chapter script

Read a few items yourself so you know what to ask. Include the rule
Jev needs in the question. It sees only what you send it.

The script takes one Noul or Choice question in a JSON file. Set
`kind` to `noul` or `choice` and put your wording in `question`.
For Choice, add `options` mapping each label to when it applies.

For example, `examples/key.json` asks whether a reader needs an API
key, access token, or service signup to follow a guide. With the
LangChain docs checked out, try it from the chapter folder:

    python ch09_jev_ask.py ask examples/key.json \
      'docs/src/oss/python/integrations/vectorstores/pg*.mdx'

Choose the paths that fit the task. You can also pipe in file paths
with `-` or text items with `--lines`, one per line. The script sends
the first 20,000 characters of each item as a separate state.

For `key.json`, the first-pass results go to `answers/key.tsv`.
Each row holds the item, its label, and a probability. Read the
sources behind flagged rows. If the question misses a distinction
that matters, refine it. Use the rows you need to finish the task.

## When to consult the TypeSafe docs

Use the instructions above for the built-in Noul and Choice command.
If a task needs an API detail the skill leaves out, search the
[local TypeSafe documentation index](references/llms.txt) and open
the relevant page. For example, “Primitives (Questions)” shows how
to ask several questions about the same state in a single request.
Refresh the index from <https://docs.typesafe.ai/llms.txt> if a link
has moved or the local copy is missing.
