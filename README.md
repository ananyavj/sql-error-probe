# sql-error-probe

**Detecting silent text-to-SQL errors from LLM hidden states**

When a language model writes SQL, some mistakes are easy to notice because the query crashes. The dangerous ones run normally and return the wrong answer. In a bank, nobody might notice.

This project asks: **does the model carry a sign of its own mistake, even when it says it is sure?** I trained a small linear probe on the hidden states of Qwen2.5-Coder 1.5B, and tested it on databases it had never seen.

**[Try the live demo](https://huggingface.co/spaces/ananyavj/sql-error-probe)**

![One wrong answer, with the doubt found inside the model drawn above the query](docs/screenshot.png)

*The model matched client numbers to account numbers. It said it was 72% sure. The probe found more doubt here than in 96% of the test answers.*

## Results

The probe was trained on 895 answers about 22 Spider databases from FINCH, locked, and then tested once on 214 answers about 5 BIRD databases. Of those, 140 were silently wrong.

The score is AUC: the chance that a wrong answer gets more doubt than a right one. 0.50 is guessing.

| Method | All answers | Within one database |
|---|---:|---:|
| Asking the model "is this correct?" | 0.726 | 0.649 |
| Simple facts (SQL length, number of joins and so on) | 0.667 | 0.615 |
| **Probe** | **0.774** (0.709 to 0.832) | **0.647** (0.549 to 0.742) |

**The first column flatters the probe.** Some databases are much harder than others, and just knowing which database a question is about already scores 0.725. Comparing answers within the same database removes that help. There, the probe still beats guessing, but it is no better than asking the model.

| Doubt | Answers | Were wrong |
|---|---:|---:|
| Low | 71 | 42% |
| Medium | 71 | 62% |
| High | 72 | 92% |

So high doubt is a useful warning, and low doubt is not a promise.

### It can learn from a few marks

A probe this small retrains in a fraction of a second, so it can learn from a user's own "right" and "wrong" marks. I simulated this on 10 Spider databases:

| Answers marked | 0 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|
| AUC on other questions about that database | 0.698 | 0.725 | 0.746 | 0.746 |

It helped in 7 of 10 databases. The average gain was 0.047, with a 95% range of -0.001 to 0.116, so this is promising and not yet proven.

### A finding about the dataset

In the 1,100 Spider questions in FINCH, **188 reference queries (17%) find nothing only because of upper and lower case**. The text values in the reference SQL are in lower case, for example `name = 'brown'`, while the databases store them with capitals. After I compared text without looking at case, and also accepted the right columns in a different order, 74 answers that had been marked wrong turned out to be right. All results here use the corrected marks.

## How it works

```
question + table definitions
        |
Qwen2.5-Coder 1.5B writes SQL  ->  the query runs, read-only  ->  rows
        |
hidden states at layer 20, for every token it wrote
        |
linear probe (1,536 weights)  ->  one doubt score per token
        |
average  ->  low, medium or high doubt
```

Because the probe is linear, the score of a query is exactly the average of its token scores. That is what the line in the demo shows.

How I kept the test honest:

- **Split by database.** Training and testing never share a database.
- **Locked before the fresh test.** Layer, strength and weights were fixed using Spider only.
- **Crashes are left out.** Anyone can notice a crash, so counting them would make the probe look better.
- **Simple baselines.** The probe has to compete with the model's own opinion and with plain facts about the query.
- **Shuffled labels.** With random labels the same method scores 0.50, as it should.

## The demo, and how this would work in a company

The demo shows the idea on public data. A company would need more, and this table is the plan for getting there.

| | Demo now | Full version later |
|---|---|---|
| **Databases** | Four public databases, or attach a SQLite or CSV file of up to 20 MB | Connect directly to PostgreSQL, MySQL, Snowflake and others, with a read-only account |
| **Large schemas** | The whole schema goes into the prompt, so very large databases do not fit | Find the relevant tables first, then show the model only those |
| **MongoDB and graph databases** | Not supported | A separate probe for each query language (MongoDB queries, Cypher), because this one only learned from SQL |
| **Who writes the query** | The model, or your own SQL (experimental, because the probe has not been tested on SQL written by people) | Both, after testing the probe on SQL written by analysts |
| **Learning from marks** | Right and wrong marks retrain the probe for that visitor. They stay in the browser page and disappear when it closes | Marks are saved for each company, with who marked what and when. A new probe replaces the old one only if it does better on marks that were held back |
| **What happens at high doubt** | The page warns the user | The answer is held and sent to a person to check |
| **Privacy** | Questions and attached files go to Hugging Face's server. Attached files are deleted after about an hour. The page asks people not to attach private data | The model, the probe and the data all run on the company's own computers, so nothing leaves |
| **Records** | None | A log of every question, query, doubt score and decision, for audits |

The idea that makes this practical is that **only the probe is trained, never the language model**. Each company could have its own 1,536 weights, learned from its own marks, without sharing its data or paying for large training runs.

## Limits

- It finds doubt, not truth. It cannot say that an answer is right.
- It does not point to the exact mistake. The line also rises in places where nothing is wrong.
- It misses mistakes the model makes without any doubt. The Examples page shows two.
- The fresh test has only five databases. In one of them (`retail_world`) the probe scored 0.487, the same as guessing.
- A few answers marked wrong in the BIRD test are open to argument, for example when the question asks for first names and the reference query also returns last names.
- The probe is tied to one language model. Another model needs its own probe.
- Learning from marks was tested as a simulation on small databases, not with real users.

## Run it yourself

```
python -m venv .venv
.venv\Scripts\activate          # Windows. On macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py              # recreates the result tables, no GPU needed
python -m pytest                # tests
python app.py                   # the demo, at http://localhost:7860
```

The demo downloads about 3 GB the first time. Without a GPU it needs about 8 GB of free memory and an answer can take a minute or more.

| Folder | What is inside |
|---|---|
| `notebooks/` | The four experiments, in order. They run on a free Kaggle GPU |
| `probe/` | The probe, the language model reader, and safe database access |
| `data/` | Every answer with its mark, and the hidden states used for training |
| `web/` | The page |
| `evaluate.py` | Recreates the numbers in this README |

Notebook 3 trains the probe with gradient descent in PyTorch and compares layers. The final probe in `probe/model.py` is also linear but is fitted with ridge regression, which has an exact solution. I chose it using the Spider databases only: on the same split it scored 0.73 against 0.68 for gradient descent at that layer, and it retrains almost instantly, which is what makes learning from marks possible.

## Data and credit

Questions, reference SQL and databases come from [FINCH](https://huggingface.co/datasets/domyn/FINCH) by Domyn ([paper](https://arxiv.org/abs/2510.01887)), licensed CC BY-NC 4.0. FINCH includes material from Spider and BIRD. The files in `data/` contain parts of FINCH and carry the same licence. The language model is [Qwen2.5-Coder 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (Apache 2.0). The fonts are Schibsted Grotesk and IBM Plex Mono (SIL Open Font License).

This is an independent project. It is not made or endorsed by Domyn.

Made by Ananya ([ananyavj](https://github.com/ananyavj)).
