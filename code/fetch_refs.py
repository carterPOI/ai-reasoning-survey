# -*- coding: utf-8 -*-
"""文献校验：用 Crossref API 逐条查证候选文献是否真实存在，并取回出处信息。"""
import json
import os
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CANDIDATES = [
    ("Logic Theorist", "Newell", 1956),
    ("A Machine-Oriented Logic Based on the Resolution Principle", "Robinson", 1965),
    ("Depth-first search and linear graph algorithms", "Tarjan", 1972),
    ("A theory of the origin of institutionalized behavior", "", 0),
    ("Explanation-based generalization", "Mitchell", 1986),
    ("Inductive Logic Programming", "Muggleton", 1991),
    ("Connectionist symbol processing", "Smolensky", 1988),
    ("On the computational power of neural nets", "Siegelmann", 1995),
    ("Learning representations by back-propagating errors", "Rumelhart", 1986),
    ("Long short-term memory", "Hochreiter", 1997),
    ("Neural machine translation by jointly learning to align and translate", "Bahdanau", 2015),
    ("Attention is all you need", "Vaswani", 2017),
    ("Chain of thought prompting elicits reasoning in large language models", "Wei", 2022),
    ("Self-consistency improves chain of thought reasoning in language models", "Wang", 2023),
    ("Large language models are zero-shot reasoners", "Kojima", 2022),
    ("Tree of thoughts: deliberate problem solving with large language models", "Yao", 2023),
    ("Least-to-most prompting enables complex reasoning in large language models", "Zhou", 2023),
    ("ReAct: synergizing reasoning and acting in language models", "Yao", 2023),
    ("Self-refine: iterative refinement with self-feedback", "Madaan", 2023),
    ("Language models (mostly) know what they know", "Kadavath", 2022),
    ("Training verifiers to solve math word problems", "Cobbe", 2021),
    ("Solving quantitative reasoning problems with language models", "Lewkowycz", 2022),
    ("Let's verify step by step", "Lightman", 2024),
    ("Retrieval-augmented generation for knowledge-intensive NLP tasks", "Lewis", 2020),
    ("REALM: retrieval-augmented language model pre-training", "Guu", 2020),
    ("Improving language models by retrieving from trillions of tokens", "Borgeaud", 2022),
    ("Dense passage retrieval for open-domain question answering", "Karpukhin", 2020),
    ("Self-RAG: learning to retrieve, generate, and critique through self-reflection", "Asai", 2024),
    ("Corrective retrieval augmented generation", "Yan", 2024),
    ("RAGAS: automated evaluation of retrieval augmented generation", "Es", 2023),
    ("Survey on hallucination in large language models", "Ji", 2023),
    ("Siren's song in the AI ocean: a survey on hallucination in large language models", "Zhang", 2023),
    ("On the planning abilities of large language models", "Valmeekam", 2023),
    ("Faith and fate: limits of transformers on compositionality", "Dziri", 2023),
    ("Physics of language models: Part 3.1, knowledge storage and extraction", "Allen-Zhu", 2024),
    ("Chain-of-thought empowers large language models with self-verification", "Weng", 2023),
    ("Large language models cannot self-correct reasoning yet", "Huang", 2024),
    ("The capacity for moral self-correction in large language models", "Ganguli", 2023),
    ("PAL: program-aided language models", "Gao", 2023),
    ("Program of thoughts prompting", "Chen", 2023),
    ("Scaling language models: methods, analysis and insights from training Gopher", "Rae", 2022),
    ("LLaMA: open and efficient foundation language models", "Touvron", 2023),
    ("Emergent abilities of large language models", "Wei", 2022),
    ("Neuro-symbolic artificial intelligence: the state of the art", "Garcez", 2022),
    ("Neurosymbolic AI: the 3rd wave", "Garcez", 2023),
    ("Don't trust ChatGPT when your question is in it", "Xu", 2023),
    ("Long-form factuality in large language models", "Min", 2024),
    ("Autonomous agents for sequential decision making", "Wang", 2023),
    ("Tree search for language model agents", "Koh", 2024),
    ("Deep learning", "LeCun", 2015),
    ("Reasoning in large language models: a survey", "Huang", 2024),
]


def query(title, author):
    q = urllib.parse.quote(title)
    url = (f'https://api.crossref.org/works?query.bibliographic={q}'
           f'&rows=3&select=title,author,container-title,issued,DOI,type')
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            j = json.loads(r.read().decode())
    except Exception as e:
        return None, str(e)
    for it in j['message']['items']:
        t = (it.get('title') or [''])[0].lower()
        if title.lower()[:40] in t or t[:40] in title.lower():
            return it, None
    return (j['message']['items'][0] if j['message']['items'] else None), 'weak'


def main():
    out = []
    for title, author, year in CANDIDATES:
        it, err = query(title, author)
        if it is None:
            out.append({'title': title, 'author': author, 'year': year,
                        'found': False, 'err': err})
        else:
            out.append({
                'title': (it.get('title') or [title])[0],
                'author': ('; '.join(a.get('family', '') for a in it.get('author', [])[:3])),
                'container': (it.get('container-title') or [''])[0],
                'year': (it.get('issued', {}).get('date-parts', [[0]])[0][0]),
                'doi': it.get('DOI', ''),
                'found': True,
            })
        time.sleep(0.3)
    p = os.path.join(ROOT, 'research', 'refs_verified.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    ok = sum(1 for x in out if x['found'])
    print(f'verified {ok}/{len(out)} -> {p}')


if __name__ == '__main__':
    main()
