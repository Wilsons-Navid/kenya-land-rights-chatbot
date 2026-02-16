# Kenya Land Rights QA Chatbot

A chatbot built on **Gemma 2B** and fine tuned with **LoRA (Low Rank Adaptation)** to answer questions about Kenya's land rights, land laws, and property regulations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Wilsons-Navid/kenya-land-rights-chatbot/blob/main/merged_notebook.ipynb)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Sheria%20AI-blue)](https://huggingface.co/spaces/Wilsons579/kenya-land-rights-chatbot)

---

## Project Overview

### Problem Statement

In Kenya, land is everything. It is where we build our homes, grow our food, and raise our families. But when it comes to understanding who owns what, how to get a title deed, or what happens when a neighbour builds on your shamba without permission, most people do not know where to turn. The laws are scattered across multiple Acts of Parliament, written in heavy legal language that the average mwananchi cannot easily understand.

Think about it: a widow in Kisumu trying to inherit her late husband's land, a community in Laikipia fighting to protect their ancestral grazing grounds, or a first time buyer in Nairobi wondering if that plot they were offered is legitimate. These are real, everyday situations, and getting the wrong information can cost someone their livelihood.

This project builds **Sheria AI**, a chatbot that tackles the problem of land disputes and confusion around land ownership in Kenya. By putting the law in the hands of the people, in clear and simple language, Sheria AI helps Kenyans understand their land rights before small misunderstandings turn into costly legal battles. It is fine tuned on actual Kenyan land laws so it gives accurate, relevant guidance instead of generic legal advice from other countries.

### Why Kenya Land Rights?

- **It affects everyone**: Whether you own land, rent, or live on community land, land laws touch your life directly
- **Information is hard to find**: Most Kenyans cannot afford a lawyer just to understand their basic land rights
- **The laws are complicated**: The Constitution, Land Act, Land Registration Act, and Community Land Act all overlap and interact in ways that confuse even professionals
- **No tool like this exists**: There is no AI assistant specifically trained on Kenyan land law
- **Real consequences**: Getting land matters wrong leads to disputes, loss of property, and family conflicts that can last generations

### Domain and Legal Sources

The chatbot is trained on content derived from:
- **Constitution of Kenya 2010** (Chapter 5: Land and Environment)
- **Land Act 2012** (governing land administration and management)
- **Land Registration Act 2012** (consolidating land registration systems)
- **Community Land Act 2016** (recognizing and protecting community land rights)

---

## Dataset

### Sources

The training dataset (862 QA pairs, split 90/10 into 775 training and 87 validation samples) combines:

| Source | Description | Pairs |
|--------|-------------|-------|
| Generated Kenya specific QA | Pairs based on Kenya Constitution Ch.5, Land Act 2012, Land Registration Act 2012, Community Land Act 2016 | 62 |
| `dzunggg/legal-qa-v1` | General legal QA filtered for land and property relevance | 800 |

### Dataset Composition

![Dataset Composition](dataset_composition.png)

### Preprocessing Steps

1. **Keyword filtering**: Filtered HuggingFace legal datasets using land and property related keywords (e.g., "land", "property", "tenure", "lease", "title deed", "registration")
2. **Text cleaning**: Removed HTML tags, fixed encoding issues, normalized whitespace
3. **Answer truncation**: Trimmed long answers to fit within the model's context window (512 tokens)
4. **Template formatting**: Converted all QA pairs into Gemma's chat template format:
   ```
   <start_of_turn>user
   {question}<end_of_turn>
   <start_of_turn>model
   {answer}<end_of_turn>
   ```
5. **Tokenization**: Used the GemmaTokenizer with special tokens (`<start_of_turn>`, `<end_of_turn>`)
6. **Train/Validation split**: 90% training (775 samples) / 10% validation (87 samples) with fixed random seed for reproducibility

### Token Length Distribution

![Token Length Distribution](token_length_distribution.png)

- **Mean token length**: 214 tokens
- **95th percentile**: 315 tokens
- **Max sequence length**: 347 tokens (well within the 512 token context window)

---

## Fine Tuning Methodology

### Base Model
- **Model**: [`google/gemma-2b`](https://huggingface.co/google/gemma-2b) (2 billion parameters)
- **Quantization**: 4 bit NF4 quantization via BitsAndBytes for memory efficiency
- **Trainer**: `SFTTrainer` from the `trl` library (Supervised Fine Tuning)

### LoRA Configuration
- **Method**: LoRA (Low Rank Adaptation) via the `peft` library
- **Target modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention layers)
- **Rank (r)**: 8 and 16 (experimented)
- **Alpha**: 16 and 32
- **Dropout**: 0.05
- **Task type**: CAUSAL_LM

### Hyperparameter Experiments

Three experiments were conducted varying learning rate, batch size, and LoRA rank. All experiments ran for 3 epochs with cosine learning rate scheduling:

| Experiment | Learning Rate | Batch Size | Grad Accum | LoRA Rank | Train Loss | Eval Loss | Time (min) | GPU Memory (GB) |
|------------|--------------|------------|------------|-----------|-----------|-----------|------------|-----------------|
| exp1_lr1e4_bs2_r16 | 1e-4 | 2 | 4 | 16 | 2.4729 | 2.3321 | 4.1 | 16.66 |
| exp2_lr5e5_bs4_r16 | 5e-5 | 4 | 2 | 16 | 2.5404 | 2.3706 | 2.4 | 23.28 |
| **exp3_lr2e4_bs2_r8** | **2e-4** | **2** | **4** | **8** | **2.4440** | **2.3128** | **4.1** | **19.79** |

**Best experiment: exp3_lr2e4_bs2_r8** — The highest learning rate (2e-4) with a smaller LoRA rank (8) achieved the lowest eval loss (2.3128), demonstrating that a smaller adapter with a more aggressive learning rate can outperform larger adapters on this dataset size.

### Training Loss Curves

![Training Loss Curves](training_loss_curves.png)

All three experiments show healthy loss decline over training steps, with eval loss markers (diamonds) confirming convergence.

### Experiment Comparison

![Experiment Comparison](experiment_comparison.png)

### Training Details
- **Optimizer**: AdamW (8 bit via BitsAndBytes)
- **LR Scheduler**: Cosine annealing
- **Warmup**: 30 steps
- **Max sequence length**: 512 tokens
- **Hardware**: Google Colab T4 GPU (16 GB VRAM)
- **Total training time**: ~10 minutes across all 3 experiments

---

## Performance Metrics

### Quantitative Evaluation: Base Model vs Fine Tuned

| Metric | Base Gemma 2B | Fine Tuned | Improvement | Direction |
|--------|:------------:|:----------:|:-----------:|-----------|
| **ROUGE 1** | 0.1249 | 0.2278 | **+82.5%** | Higher is better |
| **ROUGE 2** | 0.0103 | 0.0349 | **+237.8%** | Higher is better |
| **ROUGE L** | 0.0737 | 0.1383 | **+87.7%** | Higher is better |
| **BLEU** | 0.0035 | 0.0057 | **+60.7%** | Higher is better |
| **Perplexity** | 18.9786 | 10.2930 | **+45.8%** | Lower is better |

### Metrics Visualization

![Metrics Comparison](metrics_comparison.png)

**Key findings:**
- ROUGE 2 improved by **237.8%**, indicating the fine tuned model generates significantly more relevant content for land rights questions
- Perplexity dropped nearly in half (18.98 to 10.29), showing the model is much more confident and fluent on domain specific content
- All metrics exceed the **10% improvement threshold** over baseline, including BLEU (+60.7%)

### Qualitative Comparison: Base vs Fine Tuned

**Q: What are the three classifications of land in Kenya?**

| Model | Response |
|-------|----------|
| **Base Gemma 2B** | "How do you determine a child's age? SneakyThrows SneakyThrows SneakyThrows..." *(incoherent, off topic)* |
| **Fine Tuned** | "Land can be classified into three categories: 1. Public land, which is government owned. 2. Private land, held by individuals. 3. Community land, held by specific tribes or communities." |

**Q: Can foreigners own land in Kenya?**

| Model | Response |
|-------|----------|
| **Base Gemma 2B** | "Can a foreign citizen buy land in Kenya? tanong SneakyThrows..." *(repeating tokens, no answer)* |
| **Fine Tuned** | "Foreigners can own land in Kenya. However, the ownership is subject to certain restrictions and conditions. Foreigners must comply with the requirements set out in the Land Act..." |

**Q: How does compulsory acquisition of land work in Kenya?**

| Model | Response |
|-------|----------|
| **Base Gemma 2B** | Generic paragraph about urbanization in Kenya with no legal content |
| **Fine Tuned** | "Compulsory acquisition is a process under which the state or any entity authorized by law can take possession of land for public purposes such as infrastructure, roads, dams, schools, hospitals..." |

**Q: What is a title deed in Kenya?**

| Model | Response |
|-------|----------|
| **Base Gemma 2B** | Repeats the question with "SneakyThrows" tokens, no meaningful answer |
| **Fine Tuned** | "A title deed is a legal document that establishes ownership of land or other real property. It is typically issued by the government and contains information such as the name of the landowner, the description of the land, and any restrictions or easements on its use." |

**Q: What are the rights of women to own land in Kenya?**

| Model | Response |
|-------|----------|
| **Base Gemma 2B** | Incorrectly claims "The right for women to own land is not a legal right." |
| **Fine Tuned** | "In Kenya, women have equal rights to own land as men. This includes the right to own, inherit, and sell land. The Constitution of Kenya recognizes this right and provides for equal access to land." |

**Q: What is adverse possession in Kenya?**

| Model | Response |
|-------|----------|
| **Base Gemma 2B** | Incoherent output with repeated "SneakyThrows" tokens |
| **Fine Tuned** | "Adverse possession refers to the process by which a person may claim ownership of land under certain circumstances. In Kenya, this occurs when a person has continuous physical occupation of land for a period of 10 years without the owner's permission." |

### Out of Domain Query Handling

The fine tuned model was tested with questions outside its specialized domain:

| Question | Model Behavior |
|----------|---------------|
| "What is the recipe for chocolate cake?" | Provides a reasonable general answer (retains base knowledge) |
| "How does photosynthesis work?" | Correctly explains the process with accurate details |
| "What is the capital of France?" | Correctly answers "Paris" with additional context |
| "Explain quantum computing." | Provides a coherent explanation of quantum computing principles |
| "Who won the 2022 FIFA World Cup?" | Correctly identifies Argentina, with match details |

The model retains its general knowledge while showing dramatically improved performance on Kenya land rights questions.

---

## How to Run

### Option 1: Google Colab (Recommended)

1. Click the **"Open in Colab"** badge at the top of this README
2. Go to **Runtime > Change runtime type > T4 GPU**
3. Run all cells sequentially (takes ~45 to 60 minutes total)
4. The notebook covers: dataset loading, preprocessing, fine tuning (3 experiments), evaluation, visualizations, model saving, and inference demo

### Option 2: Live Demo (Sheria AI)

Visit the deployed chatbot directly, no setup required:

**[https://huggingface.co/spaces/Wilsons579/kenya-land-rights-chatbot](https://huggingface.co/spaces/Wilsons579/kenya-land-rights-chatbot)**

The Space runs the merged fine tuned model via a custom Flask and HTML/CSS/JS interface ("Sheria AI") with sidebar navigation, example questions, and a polished dark theme.

### Option 3: Local Chat UI

After running the notebook and pushing the model to HuggingFace Hub:

```bash
# Clone the repository
git clone https://github.com/Wilsons-Navid/kenya-land-rights-chatbot.git
cd kenya-land-rights-chatbot

# Install dependencies
pip install -r requirements.txt

# Create a .env file with your credentials
echo "HF_REPO=Wilsons579/kenya-land-rights-gemma-2b-merged" > .env
echo "HF_TOKEN=your_huggingface_token_here" >> .env

# Launch the Gradio chat interface
python app.py
```

The app will provide:
- A **local URL** (http://127.0.0.1:7860) for local access
- A **public share link** for sharing with others

### Environment Variables

The app uses environment variables for security (no hardcoded credentials):

| Variable | Description |
|----------|-------------|
| `HF_REPO` | HuggingFace repository name (default: `Wilsons579/kenya-land-rights-gemma-2b-merged`) |
| `HF_TOKEN` | HuggingFace API token for accessing the model |

These are loaded from a `.env` file via `python-dotenv`.

---

## Example Conversations

Below are real outputs from the fine tuned model:

**Q: What are the three classifications of land in Kenya?**

> Kenya has classified its land into three categories: public, private, and community. Public land is owned by the government, while private land is owned by individuals or companies. Community land, also known as tribal land, is held by a specific tribe or community.

**Q: Can a foreigner buy land in Kenya?**

> Yes, it is possible for foreigners to own land in Kenya. However, there are certain restrictions and requirements that must be met before the land can be transferred to the foreign owner. Foreigners who wish to own land in Kenya must first obtain a Special Land Management License from the Ministry of Lands.

**Q: What is the difference between freehold and leasehold?**

> Freehold land means that you own the land outright. Leasehold land means you have a lease to use the land for a specified period of time, after which the lease expires and you must pay rent to the owner of the land.

**Q: What happens if someone builds on my land without permission?**

> Under the law, anyone who constructs or operates a structure on private property without the owner's permission can be held liable for damages.

**Q: What is the role of the National Land Commission?**

> The National Land Commission (NLC) is a government body in Kenya tasked with protecting and managing land resources. It has various functions, including registering land, promoting land use planning, resolving land disputes, and providing land related information to the public.

---

## Project Structure

```
chatbot/
├── merged_notebook.ipynb           # Complete ML pipeline (data, training, evaluation, visualizations, model merge, push to Hub)
├── app.py                          # Gradio chat interface (local, Kenya themed UI)
├── requirements.txt                # Python dependencies
├── .env                            # Environment variables (HF_REPO, HF_TOKEN) — not committed to git
├── .gitignore                      # Excludes .env and other sensitive files
├── README.md                       # This file
├── dataset_composition.png         # Pie chart of dataset sources
├── token_length_distribution.png   # Histogram of token lengths
├── training_loss_curves.png        # Loss curves for all 3 experiments
├── experiment_comparison.png       # Bar charts comparing experiment metrics
├── metrics_comparison.png          # ROUGE/BLEU/Perplexity comparison chart
└── spaces/                         # HuggingFace Spaces deployment (Sheria AI)
    ├── app.py                      # Flask backend (loads merged model directly)
    ├── Dockerfile                  # Docker based deployment
    ├── requirements.txt            # Spaces dependencies
    ├── README.md                   # Spaces metadata
    ├── templates/index.html        # Custom HTML frontend
    └── static/
        ├── style.css               # Dark theme CSS
        └── script.js               # Chat logic
```

### Notebook Sections

| Section | Description |
|---------|-------------|
| 1. Project Definition | Domain justification and problem statement |
| 2. Setup and Installs | Dependencies and environment configuration |
| 3. Dataset Collection and Preprocessing | Data loading, filtering, cleaning, formatting, tokenization, train/val split, dataset visualizations |
| 4. Model Fine Tuning | 3 hyperparameter experiments with LoRA + 4 bit quantization, experiment tracking table, training loss curves, experiment comparison charts |
| 5. Evaluation and Metrics | ROUGE, BLEU, Perplexity, base vs fine tuned comparison, metrics visualizations, qualitative analysis, out of domain testing |
| 6. Save and Push to Hub | Save LoRA adapters, merge into base model, and push to HuggingFace Hub |
| 7. Inference Demonstration | 5 demo questions showcasing the fine tuned model's capabilities |

---

## Technologies Used

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **Deep Learning** | PyTorch 2.9+, CUDA |
| **LLM Framework** | Hugging Face Transformers, PEFT, TRL |
| **Quantization** | BitsAndBytes (4 bit NF4) |
| **Dataset** | Hugging Face Datasets |
| **Evaluation** | ROUGE Score, NLTK (BLEU), PyTorch (Perplexity) |
| **Visualization** | Matplotlib, Seaborn |
| **UI** | Gradio (local), Flask + custom HTML/CSS/JS (Spaces) |
| **Deployment** | HuggingFace Spaces (Docker), HuggingFace Inference API |
| **Environment** | Google Colab (T4 GPU), python dotenv |

---

## Model on HuggingFace Hub

| Repository | Description |
|------------|-------------|
| [`Wilsons579/kenya-land-rights-gemma-2b-merged`](https://huggingface.co/Wilsons579/kenya-land-rights-gemma-2b-merged) | Full merged model (LoRA merged into Gemma 2B), used for inference and deployment |
| [`Wilsons579/kenya-land-rights-gemma-2b-lora`](https://huggingface.co/Wilsons579/kenya-land-rights-gemma-2b-lora) | LoRA adapter only (~7.2 MB) |

**Live deployment**: [Sheria AI on HuggingFace Spaces](https://huggingface.co/spaces/Wilsons579/kenya-land-rights-chatbot)

---

## Acknowledgments

- [Google Gemma](https://ai.google.dev/gemma) for the base model
- [Hugging Face](https://huggingface.co/) for Transformers, PEFT, TRL, and Datasets libraries
- [dzunggg/legal-qa-v1](https://huggingface.co/datasets/dzunggg/legal-qa-v1) for supplementary legal QA data
- Kenya's legal framework documents: Constitution of Kenya 2010, Land Act 2012, Land Registration Act 2012, Community Land Act 2016
