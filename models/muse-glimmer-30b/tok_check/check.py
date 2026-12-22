"""Relay's Glimmer tokenizer, template and reply parser against the reference (tokenizer.json via pytok, chat_template.jinja via jinja2).
usage: check.py <model dir> <relay binary>"""
import sys, json, random, subprocess, glob, unicodedata, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pytok import Tok; from chatref import render
W, B = sys.argv[1:3]; t = Tok(W); random.seed(5)
def run(reqs):
    o = subprocess.run([B, 'glimmer-text', W], input='\n'.join(json.dumps(r) for r in reqs) + '\n', capture_output=True, text=True); assert o.returncode == 0, o.stderr
    return [json.loads(l) for l in o.stdout.splitlines()]
cats = {}
for c in list(range(0x20, 0x3000)) + list(range(0xA000, 0xD7A0)) + list(range(0xF900, 0x10500)) + list(range(0x1D400, 0x1F700)):
    cats.setdefault(unicodedata.category(chr(c)), []).append(chr(c))
for k in ('Cs', 'Cn', 'Co'): cats.pop(k, None)
def rnd():
    s = ''
    for _ in range(random.randint(1, 30)):
        r = random.random()
        if r < .35: s += random.choice(cats[random.choice(list(cats))])
        elif r < .6: s += random.choice(["'s", "'RE", "'Ll", "'", " ", "  ", "\n", "\r\n", "\t", "/", "\n/", "123", "4567", "A", "b", "McDonald", "HTTPServer", "é", "e\u0301", "ǅ", "ʰ", "中文", " the", "—", "...", "{\n", "();\n\n"])
        else: s += random.choice('abcXYZ019 _-.,;:!?()[]{}<>|/\\"\'\n ')
    return s
texts = [rnd() for _ in range(4000)] + ["<|start|>user<|message|>hi<|eot|>", "a<|eot|>b", "<|nope|>", ""]
for f in glob.glob('engine/src/*.rs')[:6] + glob.glob('*.md') + glob.glob('models/*/kernels/*.cu')[:2]: texts.append(open(f).read()[:60000])
got = run([{'text': x} for x in texts]); bad = [(x, g, t.enc(x)) for x, g in zip(texts, got) if g != t.enc(x)]
print(f'tokenizer: {len(texts) - len(bad)}/{len(texts)} equal, {sum(map(len, got))} tokens'); [print(' ', ascii(x[:90]), [t.dec([i]) for i in g[:20]], [t.dec([i]) for i in w[:20]]) for x, g, w in bad[:4]]
fn = lambda n, d, p: {'type': 'function', 'function': {'name': n, 'description': d, 'parameters': p}}
T = [fn('get_weather', 'Weather <|now|> "here"', {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer', 'default': 1.5}}, 'required': ['city']}), fn('noop', '', {}), fn('x.y', 'é', {'type': 'object', 'additionalProperties': True})]
u = lambda c: {'role': 'user', 'content': c}
call = lambda i, n, a: {'id': i, 'type': 'function', 'function': {'name': n, 'arguments': a}}
C = [dict(messages=[u('hi')]), dict(messages=[{'role': 'system', 'content': 'Be brief. Reasoning effort: 9'}, u('a <|eot|> <image>')], reasoning_effort='low'),
     dict(messages=[{'role': 'system', 'content': 'S'}, u([{'type': 'text', 'text': 'p1'}, {'type': 'text', 'text': ' p2'}]), {'role': 'assistant', 'content': 'ok', 'reasoning_content': 'hm'}, u('more')], tools=T, reasoning_effort='high'),
     dict(messages=[u('w?'), {'role': 'assistant', 'content': 'Checking', 'reasoning': 'r', 'tool_calls': [call('1', 'get_weather', {'city': 'A "q" <b>', 'days': 3}), call('2', 'x.y', {'l': [1, 'é', None], 'b': True, 'n': None, 'f': 1.0, 'o': {'a': 1}})]},
                    {'role': 'tool', 'tool_call_id': '1', 'content': 'sun'}, {'role': 'tool', 'tool_call_id': '2', 'content': ''}, {'role': 'assistant', 'content': 'Done'}, {'role': 'assistant', 'content': 'x', 'tool_calls': [call('3', 'noop', {})]}, {'role': 'tool', 'name': 'noop', 'content': 'k'}], tools=T, reasoning_effort='medium'),
     dict(messages=[{'role': 'developer', 'content': 'D'}, {'role': 'system', 'content': 'late'}, u('q'), {'role': 'assistant', 'content': '', 'reasoning_content': 'only'}, {'role': 'assistant', 'content': ''}, u('z')],
          response_format={'type': 'json_schema', 'json_schema': {'name': 'n', 'schema': {'type': 'object', 'properties': {'a': {'type': 'number'}}}}})]
def rq(c):
    c = json.loads(json.dumps(c))
    for m in c['messages']:
        for k in m.get('tool_calls', []): k['function']['arguments'] = json.dumps(k['function']['arguments'])
    return dict(c, date='2026-12-21')
ok = 0
for c, g in zip(C, run([rq(c) for c in C])):
    c = dict(c); w = render(W, c.pop('messages'), current_date='2026-12-21', **c); ok += g == w
    if g != w: i = next((i for i, (a, b) in enumerate(zip(g, w)) if a != b), 0) if isinstance(g, str) else 0; print('  template differs:', repr(g[max(0, i - 60):i + 60]) if isinstance(g, str) else g, '\n   want', repr(w[max(0, i - 60):i + 60]))
print(f'template: {ok}/{len(C)} equal')
val = {'city': 'Köln "x" <y> </atem:parameter> z\nline', 'days': 3}
body = render(W, [u('w'), {'role': 'assistant', 'content': 'Looking', 'reasoning_content': 'think 1', 'tool_calls': [call('1', 'get_weather', val), call('2', 'noop', {})]}, u('e')], current_date='').split('w<|eot|><|start|>assistant')[1].split('<|eot|>')[0] + '<|eot|>'
r = run([dict(reply=body, tools=T), dict(reply=' to=self<|message|>A<|eom|><|start|>assistant to=commentary<|message|>B<|eom|><|start|>assistant to=self<|message|>C<|eom|><|start|>assistant to=user<|message|>D<|eot|>'), dict(reply='<|message|>bare'), dict(reply=' to=noop<|message|>garbage<|eot|>', tools=T)])
print('parser:', r[0]['reasoning'] == 'think 1' and r[0]['content'] == 'Looking' and [(n, json.loads(a)) for n, a in r[0]['calls']] == [('get_weather', val), ('noop', {})],
      r[1] == {'content': 'B\n\nD', 'reasoning': 'A\n\nC', 'calls': []}, r[2]['content'] == 'bare', r[3]['calls'] == [['noop', 'garbage']])
