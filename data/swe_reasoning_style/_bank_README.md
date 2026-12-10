# GitHub Patches Diverse 300

A deterministic 300-example subset sampled from `rasdani/github-patches-genesys-agentless-prompt`.

Files:

- `selected_300.jsonl`: full selected rows plus derived sampling metadata.
- `selected_300.parquet`: same rows in parquet format.
- `selected_300_metadata.csv`: compact metadata for inspection.
- `sampling_summary.json`: selection policy and distribution counts.

Sampling policy:

- Seed: `20260722`
- Filter: non-empty prompt and golden diff, at least one changed file, prompt <= 120000 chars, diff <= 25000 chars.
- Diversity: balanced round-robin over `prompt_len_bin x patch_changed_lines_bin x changed_file_count_bin`.
- Repo diversity: hard cap of one selected task per repository.

This subset is intended for fixed-stimulus solution/planning-style probes, not for evaluating agent pass rate.
