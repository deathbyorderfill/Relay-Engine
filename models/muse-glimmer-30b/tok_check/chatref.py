"""Render Meta's chat_template.jinja (reference for the Rust renderer). render(dir, messages, **kw) -> str"""
import jinja2, json
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.ext import Extension
from jinja2 import nodes
class Gen(Extension):
    tags = {'generation'}
    def parse(s, p):
        ln = next(p.stream).lineno; return nodes.Scope(p.parse_statements(['name:endgeneration'], drop_needle=True)).set_lineno(ln)
def render(d, messages, **kw):
    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Gen, 'jinja2.ext.loopcontrols'])
    e.filters['tojson'] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    def rx(m): raise ValueError(m)
    e.globals['raise_exception'] = rx
    return e.from_string(open(f'{d}/chat_template.jinja').read()).render(messages=messages, bos_token='<|begin_of_text|>', add_generation_prompt=True, **kw)
