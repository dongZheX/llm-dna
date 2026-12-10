---
language:
- en
size_categories:
- 1K<n<10K
task_categories:
- text-generation
pretty_name: wildbench
dataset_info:
- config_name: default
  features:
  - name: id
    dtype: int64
  - name: session_id
    dtype: string
  - name: conversation_input
    list:
    - name: content
      dtype: string
    - name: language
      dtype: string
    - name: redacted
      dtype: bool
    - name: role
      dtype: string
    - name: toxic
      dtype: bool
  - name: references
    struct:
    - name: gpt-4
      dtype: string
  - name: checklist
    sequence: string
  - name: length
    dtype: int64
  - name: primary_tag
    dtype: string
  - name: secondary_tags
    sequence: string
  - name: intent
    dtype: string
  - name: appropriate
    dtype: string
  splits:
  - name: test
    num_bytes: 7418465
    num_examples: 1024
  download_size: 3681202
  dataset_size: 7418465
- config_name: v2-hard
  features:
  - name: id
    dtype: string
  - name: session_id
    dtype: string
  - name: conversation_input
    list:
    - name: content
      dtype: string
    - name: language
      dtype: string
    - name: redacted
      dtype: bool
    - name: role
      dtype: string
    - name: timestamp
      dtype: 'null'
    - name: toxic
      dtype: bool
  - name: length
    dtype: int64
  - name: checklist
    sequence: string
  - name: intent
    dtype: string
  - name: primary_tag
    dtype: string
  - name: secondary_tags
    sequence: string
  - name: avg_score
    dtype: float64
  - name: var_score
    dtype: float64
  splits:
  - name: test
    num_bytes: 744190
    num_examples: 256
  download_size: 402410
  dataset_size: 744190
configs:
- config_name: v1-legacy
  data_files:
  - split: test
    path: v1/test-*
- config_name: v2
  data_files:
  - split: test
    path: v2/test-*
- config_name: v2-hard
  data_files:
  - split: test
    path: v2-hard/test-*
---

<div style="display: flex; justify-content: flex-start;"><img src="https://allenai.github.io/WildBench/wildbench_logo.png" alt="Banner" style="width: 40vw; min-width: 300px; max-width: 800px;"> </div>

# 🦁 WildBench: Benchmarking LLMs with Challenging Tasks from Real Users in the Wild



## Loading 
```python
from datasets import load_dataset
wb_data = load_dataset("allenai/WildBench", "v2", split="test")
```

## Quick Links:
- [HF Leaderboard](https://huggingface.co/spaces/allenai/WildBench)
- [HF Dataset](https://huggingface.co/datasets/allenai/WildBench)
- [Github](https://github.com/allenai/WildBench)


## Dataset Description
  

- **License:** [CC BY](https://creativecommons.org/licenses/by/4.0/)

- **Language(s) (NLP):** English

- **Point of Contact:** [Yuchen Lin](mailto:yuchenl@allenai.org)


WildBench is a subset of [WildChat](https://huggingface.co/datasets/allenai/WildChat). The use of WildChat data to cause harm is strictly prohibited.

## Data Fields 

The dataset on Hugging Face is organized with several features, each of which is designed to capture specific information pertinent to the data being represented. Here is a descriptive breakdown of each feature:

- `id`: A unique identifier for each entry, represented as an integer (`int64`). Not often used.

- `session_id`: A string that uniquely identifies an example, which is usually used as id.

- `conversation_input`: A list structure that encompasses multiple attributes related to the input of the conversation:
  - `content`: The actual text content of the conversation input, stored as a string.
  - `language`: A string indicating the language used in the conversation input.
  - `redacted`: A boolean flag (`bool`) to denote whether any part of the content has been redacted for privacy or other reasons.
  - `role`: A string indicating the role of the party in the conversation (e.g., 'user', 'assistant').
  - `toxic`: A boolean indicating whether the content contains any toxic elements.

- `references`: A list of dict items.
  - `gpt-4`: The value is the gpt-4 generation as the assistant to the next turn.

- `checklist`: A sequence of strings that could represent a set of questions to evaluate the outputs.

- `length`: An integer (`int64`) representing the length of the conversation or content. Note that this is the number of messages.

- `primary_tag`: A string that labels the entry with a primary category.

- `secondary_tags`: A sequence of strings providing additional categorizations.

- `intent`: A string indicating the underlying intent of the conversation or the interaction instance.

- `appropriate`: A string that assesses or describes whether the conversation or content is considered appropriate, potentially in terms of content, context, or some other criteria.


### Introduction of the WildBench Leaderboard

<details open><summary style="font-size: 1.5em; font-weight: bold;"> What is WildBench? Why should I use it?</summary>
<div style="font-size: 1.2em; margin-top: 30px;">
    🦁 <b>WildBench</b> is a benchmark for evaluating large language models (LLMs) on challenging tasks that are more representative of real-world applications. The examples are collected from real users by the <a href="https://wildchat.allen.ai/"><b>AI2 WildChat</b></a> project.</li>
    <br>
    <b>🆕 Motivation</b>: We aim to provide a more <strong>realistic</strong> and <strong>challenging</strong> benchmark for evaluating LLMs, as opposed to existing benchmarks that do not capture the <em>diversity</em> and <em>complexity</em> of <em>real-world</em> tasks.    
    <h2 style="color: purple">🌠 Key Features:</h2>
    <ul>
        <li><b style="color: purple">🌟 Fine-grained:</b> 
        We provide a fine-grained annotation for each example, including task types and <b>checklists</b> for evaluating the quality of responses. In addition, we use <b>length-penalized</b> Elo ratings to ensure that the quality of responses is not biased towards longer outputs.</li>
        <li><b style="color: purple">🌟 Transparent & Fair: </b> We test all LLMs on the SAME set of examples, ensuring a fair  evaluation. You can explore the data and see the difference between two models to analyze the concrete gap between any pair of LLMs. </li>
        <li><b style="color: purple">🌟 Easy & Fast:</b> WildBench (v1.0) contains 1024 examples, and it is extremely easy to add your own LLMs to our leaderboard! 1️⃣ Let us know your model ID and suggested inference configs; 2️⃣ We'll run inference and evaluation for you; 3️⃣ Voilà! We'll notify you when your results are ready on the leaderboard.</li>
        <li><b style="color: purple">🌟 Dynamic:</b> WildBench will not be a static dataset. We will continue adding new examples and updating evaluation methods. Our goal is to include new challenging examples from real users over time and provide fast yet reliable evaluations.</li>
        <li><b style="color: purple">🌟 Human Verification (ongoing):</b> Although we currently use GPT-4 as the automatic evaluator, we are also collecting human preferences here (see the 🔍 🆚 Tab). We plan to update the leaderboard by incorporating human evaluations in the near future.</li>
        <li><b style="color: purple">🌟 Community-driven:</b> In addition to collecting human preferences for improving our evaluation, we also welcome community users to contribute new examples they find challenging to top LLMs like GPT-4/Claude3. Any feedback and suggestions are welcome, and we'll do our best to upgrade our data and evaluation methods accordingly.    </li>
    </ul>
</div>
</details>


## Licensing Information

WildBench is made available under the [CC BY](https://creativecommons.org/licenses/by/4.0/) license. It is intended for research and educational use in accordance with Ai2's [Responsible Use Guidelines](https://allenai.org/responsible-use).


## Citation 

```bibtex
@article{yuchen2024wildbench,
  title={WildBench: Benchmarking LLMs with Challenging Tasks from Real Users in the Wild},
  author={Yuchen Lin, Bill and Deng, Yuntian and Chandu, Khyathi and Brahman, Faeze and Ravichander, Abhilasha and Pyatkin, Valentina and Dziri, Nouha and Le Bras, Ronan and Choi, Yejin},
  journal={arXiv e-prints},
  pages={arXiv--2406},
  year={2024}
}

```

https://arxiv.org/abs/2406.04770