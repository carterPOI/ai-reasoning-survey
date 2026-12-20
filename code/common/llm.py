# -*- coding: utf-8 -*-
"""极简 LLM 客户端（DeepSeek，OpenAI 兼容接口），支持并发与用量统计。"""
import json
import os
import threading
import time
import urllib.request

AUTH = os.path.expanduser('~/.pi/agent/auth.json')
MODEL = 'deepseek-flash'
_lock = threading.Lock()
USAGE = {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0}


def _key():
    """密钥优先从环境变量读取，其次读本机 Agent 的授权文件。密钥不会写入仓库。"""
    k = os.environ.get('DEEPSEEK_API_KEY')
    if k:
        return k
    return json.load(open(AUTH))['deepseek']['key']


def chat(messages, temperature=0.0, max_tokens=200, retries=3):
    """返回 (文本, 用量字典)。"""
    body = {
        'model': MODEL,
        'messages': messages,
        'temperature': temperature,
        'max_tokens': max_tokens,
        'stream': False,
    }
    data = json.dumps(body).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                'https://api.deepseek.com/v1/chat/completions',
                data=data,
                headers={'Content-Type': 'application/json',
                         'Authorization': 'Bearer ' + _key()},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                j = json.loads(r.read().decode())
            u = j.get('usage', {})
            with _lock:
                USAGE['calls'] += 1
                USAGE['prompt_tokens'] += u.get('prompt_tokens', 0)
                USAGE['completion_tokens'] += u.get('completion_tokens', 0)
            return j['choices'][0]['message']['content'].strip(), u
        except Exception as e:  # noqa
            if attempt == retries - 1:
                return '【调用失败】' + str(e), {}
            time.sleep(2 * (attempt + 1))


def ask(system, user, temperature=0.0, max_tokens=200):
    msgs = []
    if system:
        msgs.append({'role': 'system', 'content': system})
    msgs.append({'role': 'user', 'content': user})
    return chat(msgs, temperature=temperature, max_tokens=max_tokens)[0]


def stats():
    with _lock:
        return dict(USAGE)
