"""The language model: writes SQL, and lets us look at its hidden states while it does."""
import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model import LAYER

NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_PROMPT = 8000


class TooLong(ValueError):
    pass


@dataclass
class Reading:
    sql: str
    tokens: list          # text of each token
    states: torch.Tensor  # (tokens, 1536) at the probe's layer
    says_yes: float       # how strongly the model says "yes, this is correct"


def clean_sql(reply: str) -> str:
    block = re.search(r"```(?:sql|sqlite)?\s*(.*?)(?:```|$)", reply, re.S | re.I)
    return (block.group(1) if block else reply).strip()


class Reader:
    def __init__(self, device: str, model=None, tokenizer=None):
        self.device = device
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(NAME)
        model = model or AutoModelForCausalLM.from_pretrained(NAME)
        # Half precision on a GPU, as in the experiments. Ordinary processors need full precision.
        self.model = (model.half() if device.startswith("cuda") else model.float()).to(device).eval()
        ends = self.model.generation_config.eos_token_id
        self.ends = set(ends if isinstance(ends, list) else [ends])
        first = lambda word: self.tokenizer(word, add_special_tokens=False)["input_ids"][0]
        self.yes, self.no = [first("Yes"), first("yes")], [first("No"), first("no")]

    def _chat(self, text: str) -> list[int]:
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(prompt)["input_ids"]
        if len(ids) > MAX_PROMPT:
            raise TooLong("This database has too many tables for this small model. Try one with fewer tables.")
        return ids

    @torch.no_grad()
    def read(self, schema: str, question: str, own_sql: str | None = None) -> Reading:
        """Write SQL for the question, or read SQL that somebody else wrote as if the model had written it."""
        prompt = self._chat("Write one SQLite query that answers the question. Reply with only the SQL.\n\n"
                            f"Schema:\n{schema}\n\nQuestion: {question}")
        if own_sql:
            written = self.tokenizer(own_sql, add_special_tokens=False)["input_ids"][:512]
        else:
            ids = torch.tensor([prompt], device=self.device)
            # The model's default discourages repeated words, which is harmful for SQL. Switch it off.
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=256,
                                      do_sample=False, repetition_penalty=1.0)[0, len(prompt):].tolist()
            written = out[:next((i for i, t in enumerate(out) if t in self.ends), len(out))]
        if not written:
            raise ValueError("The model wrote nothing. Try asking in a different way.")
        hidden = self.model.model(torch.tensor([prompt + written], device=self.device), output_hidden_states=True)
        sql = own_sql or clean_sql(self.tokenizer.decode(written, skip_special_tokens=True))
        return Reading(sql, [self.tokenizer.decode([t]) for t in written],
                       hidden.hidden_states[LAYER][0, len(prompt):].float().cpu(), self._says_yes(schema, question, sql))

    def _says_yes(self, schema: str, question: str, sql: str) -> float:
        ids = self._chat(f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:\n{sql}\n\n"
                         "Does this SQL answer the question correctly? Reply with Yes or No.")
        last = self.model.model(torch.tensor([ids], device=self.device)).last_hidden_state[0, -1]
        scores = self.model.lm_head(last).float()
        return torch.sigmoid(scores[self.yes].logsumexp(0) - scores[self.no].logsumexp(0)).item()
