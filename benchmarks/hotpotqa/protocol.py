"""HotpotQA search adapter: public question -> retrieval -> final answer.

Uses the repository's Search-R1 single-query /retrieve wire format. Gold
answers, supporting facts and supplied context paragraphs are never rendered.
"""
from __future__ import annotations

from collections import Counter
import re
import string
import time
from urllib.parse import urlparse

from benchmarks.config import ProtocolSpec


def normalize_answer(text):
    text = ''.join(char for char in text.lower() if char not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answer_metrics(prediction, gold):
    """HotpotQA official answer EM/F1 semantics (not support-fact/joint scores).

    Reference: https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py
    """
    if gold is None:
        return None
    if prediction is None:
        return {'em': 0.0, 'f1': 0.0}
    pred, target = normalize_answer(prediction), normalize_answer(gold)
    em = float(pred == target)
    if pred != target and ({pred, target} & {'yes', 'no', 'noanswer'}):
        return {'em': em, 'f1': 0.0}
    p, g = pred.split(), target.split()
    overlap = sum((Counter(p) & Counter(g)).values())
    f1 = 2.0 * overlap / (len(p) + len(g)) if overlap else 0.0
    return {'em': em, 'f1': f1}


def output_instruction(spec: ProtocolSpec):
    if spec.model_family == 'qwen3.5':
        return '''You should first reason step-by-step about the current situation and write it as "Thought: <brief reasoning>".
Once you have finished reasoning, choose exactly ONE of the following response formats:

1. If you need more information:
Thought: your reasoning
Search: your search query

2. If you have enough knowledge to answer the question confidently:
Thought: your reasoning
Answer: your final answer

Provide the final answer without detailed illustrations.
For example, Answer: Beijing

Output one Thought section followed by exactly one Search or Answer line, with no other text.
Do not output both Search and Answer in the same response. After a search, wait for the search results before deciding your next action.'''
    return '''You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you have finished reasoning, choose exactly ONE of the following response formats:

1. If you need more information:
<think>your reasoning</think>
<search>your search query</search>

2. If you have enough knowledge to answer the question confidently:
<think>your reasoning</think>
<answer>your final answer</answer>

Provide your final answer within <answer> </answer> tags, without detailed illustrations.
For example, <answer>Beijing</answer>.

Output one reasoning block followed by exactly one action, with no other text.
Do not output both actions in the same response. After a search, wait for the search results before deciding your next action.'''


def parse_action(content, spec):
    """One unambiguous action only; never infer answers from reasoning prose."""
    if not isinstance(content, str):
        return None
    text = content.strip()
    if spec.parser == 'robust':
        fence = re.fullmatch(r'```[^\n]*\n(.*?)\n```', text, re.S)
        if fence:
            text = fence.group(1).strip()
    plain = spec.model_family == 'qwen3.5'
    if plain:
        reasoning = re.fullmatch(r'Thought:\s*(.+?)\n\s*((?:Search|Answer):.*)', text, re.S)
    else:
        reasoning = re.fullmatch(r'<think>\s*(.+?)\s*</think>\s*(.*)', text, re.S)
    if reasoning is None:
        return None
    text = reasoning.group(2).strip()
    if plain:
        match = re.fullmatch(r'(Search|Answer):[ \t]*(\S[^\n]*)', text)
        if match:
            return {'kind': match.group(1).lower(), 'value': match.group(2).strip()}
    else:
        flags = re.S | (re.I if spec.parser == 'robust' else 0)
        match = re.fullmatch(r'<(search|answer)>\s*(.*?)\s*</\1>', text, flags)
        if match and match.group(2).strip() and not re.search(
                r'</?(?:search|answer|think)\b', match.group(2), re.I):
            return {'kind': match.group(1).lower(), 'value': match.group(2).strip()}
    return None


class Retriever:
    """An owned persistent HTTP session for the Search-R1 service."""
    max_retries = 10
    initial_retry_delay = 1
    pool_size = 64

    def __init__(self, url, topk, timeout=30):
        import requests
        if topk <= 0 or timeout <= 0:
            raise ValueError('Invalid retrieval settings')
        if urlparse(url).scheme not in ('http', 'https'):
            raise ValueError('Retriever must be an HTTP(S) endpoint')
        self.url, self.topk, self.timeout = url, topk, timeout
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=self.pool_size,
            pool_maxsize=self.pool_size,
            pool_block=True,
            max_retries=0,
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        if urlparse(url).hostname in ('localhost', '127.0.0.1', '::1'):
            self.session.trust_env = False

    def __call__(self, query):
        import requests
        query = query.strip()
        request_payload = {'query': query, 'topk': self.topk, 'return_scores': True}
        payload, last_error = None, None
        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    self.url, json=request_payload, timeout=self.timeout)
                if response.status_code in (500, 502, 503, 504):
                    last_error = f'Search server returned HTTP {response.status_code}'
                    response.close()
                else:
                    response.raise_for_status()
                    payload = response.json()
                    break
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as exc:
                last_error = str(exc)
            except (requests.exceptions.RequestException, ValueError) as exc:
                last_error = str(exc)
                break
            if attempt < self.max_retries - 1:
                time.sleep(self.initial_retry_delay * (attempt + 1))
        if payload is None:
            return {
                'observation': 'Search request failed or timed out after retries.',
                'metadata': {'query': query, 'documents': [], 'status': 'api_error',
                             'error': last_error},
            }
        groups = payload.get('result')
        if not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], list):
            raise ValueError('Malformed Search-R1 response: expected one result list')
        documents = []
        for item in groups[0]:
            if not isinstance(item, dict):
                raise ValueError('Malformed retrieval document')
            doc = item.get('document', item)
            if not isinstance(doc, dict) or not isinstance(doc.get('contents'), str):
                raise ValueError('Retrieval document is missing contents')
            documents.append({'contents': doc['contents'], 'id': doc.get('id'),
                              'score': item.get('score')})
        text = ''.join(f'Doc {i + 1}: {doc["contents"].strip()}\n'
                       for i, doc in enumerate(documents))
        result = text.rstrip() or 'No search results found.'
        return {'observation': result,
                'metadata': {'query': query, 'documents': documents}}

    def close(self):
        self.session.close()


class HotpotQAAdapter:
    initial_observation = 'No search has been performed yet.'

    def __init__(self, task, spec: ProtocolSpec, retriever):
        self.task, self.spec, self.retriever = task, spec, retriever

    def render(self, history, observation, retained):
        if not 0 <= retained <= len(history):
            raise ValueError('Invalid retained history count')
        step_count = len(history)
        omitted = step_count - retained
        parts = ['You are an expert agent operating in a search environment.\n'
                 'Your task is to answer the following question: ' + self.task['question']]
        if omitted:
            parts.append(f'[Earlier history omitted: {omitted} step(s). '
                         'Those steps have already occurred.]')
        if retained:
            lines = [f'Prior to this step, you have already taken {step_count} step(s). '
                     f'Below are the most recent {retained} observations and '
                     'the corresponding actions you took:']
            for row in history[-retained:]:
                lines.append(f"[Observation {row['step']}: '{row['observation_before']}', "
                             f"Action {row['step']}: '{row['raw_model_output']}']")
            parts.append('\n'.join(lines))
        parts.extend([
            f'You are now at step {step_count + 1} and your current observation is:\n{observation}',
            "Now it's your turn to take an action.\n" + output_instruction(self.spec)])
        return '\n\n'.join(parts)

    def parse(self, content):
        return parse_action(content, self.spec)

    def execute(self, action):
        if action['kind'] != 'search':
            raise ValueError('Only search actions execute the retrieval environment')
        return self.retriever(action['value'])

    def score(self, answer):
        return answer_metrics(answer, self.task['answer'])


_BLOCK = re.compile(r"<(search|answer)>\s*(.*?)\s*</\1>", re.I | re.S)


_OPEN = re.compile(r"<(search|answer)>", re.I)


_PLAIN_ACTION = re.compile(r"(?mi)^\s*(Search|Answer):[ \t]*(\S[^\r\n]*)\s*$")


_PLAIN_OPEN = re.compile(r"(?mi)^\s*(Search|Answer)\s*:")


def training_action(adapter: HotpotQAAdapter, output: str):
    """Execute one unambiguous explicit action while preserving format penalty.

    This matches the established CoWISE training contract: the default parser
    decides validity; a single explicit action can still advance the environment
    when surrounding prompted-thinking syntax is malformed. We never infer an
    action from prose or choose among multiple tags.
    """
    strict = adapter.parse(output)
    if strict is not None:
        return strict, True
    if not isinstance(output, str):
        return None, False
    if adapter.spec.model_family == "qwen3.5":
        blocks = list(_PLAIN_ACTION.finditer(output))
        openings = list(_PLAIN_OPEN.finditer(output))
        if len(blocks) != 1 or len(openings) != 1:
            return None, False
        kind, value = blocks[0].group(1).lower(), blocks[0].group(2).strip()
    else:
        blocks, openings = list(_BLOCK.finditer(output)), list(_OPEN.finditer(output))
        if len(blocks) != 1 or len(openings) != 1:
            return None, False
        kind, value = blocks[0].group(1).lower(), blocks[0].group(2).strip()
    if not value:
        return None, False
    return {"kind": kind, "value": value}, False
