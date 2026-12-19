# NemoChonk Nano 95B-A7B Preview: tokenizer and chat format spec

Target: a native (std-only Rust) implementation of the Tekken tokenizer, the v15 prompt
renderer, and the output-stream parser. Written 2026-12-17.

## 0. Sources, and how far each claim can be trusted

| Tag | Meaning |
| --- | --- |
| **[FILE]** | Read directly from `tekken.json` / `params.json` / model card. Authoritative. |
| **[MC]** | Read in the `mistral_common` **1.12.0** source (see caveat below). |
| **[VLLM]** | Read in the reference vLLM fork files under `ref/`. |
| **[EXT]** | From general knowledge of `tiktoken` / vLLM internals. The source is **not** on this machine. |
| **[INF]** | Inference. Not confirmed by any source read. |
| **[OURS]** | A recommendation for our engine, not reference behaviour. |

Path shorthands used in `file:line` pointers:

- `TEK` = `/home/serverdestroyers/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json`
  (sha256 `27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c`, 1,310,754 lines)
- `CARD` = `/home/serverdestroyers/models/NemoChonk-Nano-95B-A7B-Preview/README.md`
- `MC` = `/home/serverdestroyers/.cache/uv/archive-v0/4HJ_zmAL4KO9sDOR/mistral_common`
- `REF` = `/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref`
- `FQ` = `/home/serverdestroyers/ferrite-qwen4/src`

### The main caveat: the available `mistral_common` is too old

- `mistral_common` is **not installed** for the system Python. The only copy on the machine is
  version **1.12.0**, sitting in the uv cache (`MC/../mistral_common-1.12.0.dist-info/METADATA`).
  It was read, not imported or run.
- The reference fork requires `mistral-common >= 2.0.0rc1` (`REF/README.md:92`).
- 1.12.0 does contain a v15 code path (`InstructTokenizerV15`, `MC/tokens/tokenizers/instruct.py:1423`),
  but it **cannot load this tekken.json**:
  - `model_settings_builder` in the file has a second field `json_schema` of type `"json_schema"`
    (`TEK:1310738` onward). 1.12.0's `ModelSettingsBuilder` has only `reasoning_effort`
    (`MC/tokens/tokenizers/model_settings_builder.py:187`), forbids extra fields (`MC/base.py:13`),
    and knows only the `enum` builder type (`model_settings_builder.py:11-18`).
  - The file's allowed efforts are `low / high / max`. 1.12.0's `ReasoningEffort` enum is `none / high`
    (`MC/protocol/instruct/request.py:67-80`).
- So every **[MC]** claim below is "true in the 1.12.0 v15 path". The 2.x library may differ.
  Anything that touches `reasoning_effort` values or `json_schema` is marked **[INF]**.
- `tiktoken` is also not installed, so no golden token ids from the real encoder could be produced.
  The ids in section 4.8 come from my own pure-Python model of this spec (Appendix A). They check
  internal consistency only.

## 1. `tekken.json` structure

### 1.1 Top level [FILE]

Five keys, in this order: `config`, `vocab`, `special_tokens`, `image`, `model_settings_builder`.
There is no embedded chat template and no `audio` block.

```json
"config": {
  "pattern": "<regex, see 2.1>",
  "num_vocab_tokens": 262144,
  "default_vocab_size": 262144,
  "default_num_special_tokens": 1000,
  "version": "v15"
}
"image": { "image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2 }
"model_settings_builder": {
  "reasoning_effort": { "type": "enum", "accepts_none": true, "default": "high",
                        "values": ["low", "high", "max"] },
  "json_schema":      { "type": "json_schema", "accepts_none": false, "default": null }
}
```

- `config` is at `TEK:2-7`; `vocab` starts at `TEK:9`; `special_tokens` at `TEK:1305731`;
  `image` at `TEK:1310733`; `model_settings_builder` at `TEK:1310738`.
- The loader uses only `pattern`, `default_vocab_size`, `default_num_special_tokens` and `version`
  (`MC/tokens/tokenizers/tekken.py:298-306, 353-355`). `num_vocab_tokens` is never read.
- `num_vocab_tokens` says 262144, but the vocab list has 261144 entries. Ignore the field.
- The model card calls the tokenizer "n4-v6" (`CARD:85`). The file says `v15`. The format version
  that drives all behaviour is `v15`.

### 1.2 `vocab` [FILE]

- 261,144 entries. Each has exactly three keys: `rank` (int), `token_bytes` (standard base64 with
  padding), `token_str` (string or null).
- `rank` equals the list index for every entry (checked).
- Ranks 0..255 are the 256 single bytes, with `bytes == [rank]` (checked; the loader asserts it,
  `tekken.py:684`).
- All 261,144 byte strings are unique.
- `token_str` is null for exactly the 2,468 tokens whose bytes are not valid UTF-8. For all others
  it equals the UTF-8 decoding of `token_bytes`. **Ignore `token_str`; use `token_bytes` only.**
- Token byte length: 1 to 1024. 15 tokens are 128 bytes or longer (long space runs, and one
  192-byte run of U+200B).
- Every multi-byte token can be split into two lower-ranked tokens (checked). The file has no merge
  list; merges are implied by rank (section 2.2).
- No special-token string (`<s>`, `[INST]`, `[THINK]`, ...) exists as a vocab byte string (checked
  for the main ones).

### 1.3 `special_tokens` [FILE]

- Exactly 1000 entries, keys `rank`, `token_str`, `is_control`. `rank` equals the list index.
- The file lists all 1000 explicitly, so the loader's filler generation
  (`tekken.py:206-214`, template `<SPECIAL_{id}>`) adds nothing here.
- 28 are named. The other 972 are placeholders named `<SPECIAL_{rank}>`, all `is_control: true`.

### 1.4 Token id assignment

- Special tokens take ids `0..999` (id = special rank). [MC `tekken.py:241-242`]
- BPE tokens take ids `1000..262143`: **id = vocab rank + 1000**. [MC `tekken.py:485`]
- Total = 1000 + 261,144 = **262,144** = `params.json` `vocab_size`. [FILE]
- The inner vocab is truncated to `default_vocab_size - default_num_special_tokens` = 261,144
  entries (`tekken.py:219-223, 672-676`). Here that is the whole list.

## 2. Encoding

### 2.1 Pre-tokenisation regex [FILE]

Exact pattern, as the regex engine sees it after JSON unescaping (`TEK:3`):

```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

This is **not** the older Tekken pattern and not the Qwen pattern in `FQ/tok/mod.rs:68`.
It splits on case (camelCase), groups digits in threes, and has no contraction rule.

How it is applied:

- The reference passes it to `tiktoken.Encoding(pat_str=pattern, ...)` (`tekken.py:228-233`). [MC]
- tiktoken runs it with the Rust `fancy-regex` crate: Perl-style leftmost-first alternation and
  backtracking, Unicode classes, `\s` = Unicode `White_Space`. [EXT]
- The text is scanned left to right with non-overlapping matches. Each match is one "piece". [EXT]
- No normalisation (no NFC, no lowercasing, no prefix space) is applied before matching. [MC:
  `tekken.py:484` passes the string straight to tiktoken]

Character classes used below (a "char" is one Unicode scalar value):

| Name | Definition |
| --- | --- |
| `L` | general category Lu, Ll, Lt, Lm or Lo |
| `N` | general category Nd, Nl or No |
| `M` | general category Mn, Mc or Me |
| `WS` | `White_Space`: U+0009..000D, 0020, 0085, 00A0, 1680, 2000..200A, 2028, 2029, 202F, 205F, 3000 |
| `X` | any char except `\r`, `\n`, `L`, `N` (so it includes spaces, tabs, punctuation, `M`) |
| `U` | Lu, Lt, Lm, Lo or `M` |
| `W` | Ll, Lm, Lo or `M` |
| `P` | any char that is not `WS`, not `L`, not `N` (includes `M`, punctuation, symbols, controls) |

Deterministic matcher. At char position `p`, try the alternatives in order and take the first that
matches. `run(i, C)` is the end of the maximal run of class `C` starting at `i`.

1. **`X? U* W+`** (word, optionally led by one non-letter char such as a space).
   For `q` in [`p+1` if `text[p]` is `X`, then `p`]: let `ue = run(q, U)`; for `k` from `ue` down
   to `q`: let `we = run(k, W)`; if `we > k`, match ends at `we`.
2. **`X? U+ W*`** (all-caps or uncased word). For `q` as above: `ue = run(q, U)`; if `ue > q`,
   match ends at `run(ue, W)`.
3. **`N{1,3}` with lookahead** (digits). If `text[p]` is `N`: `n = run(p, N) - p`; match length is
   `((n - 1) mod 3) + 1`. Digits are grouped in threes aligned to the right end of the run:
   `1234567` gives `1`, `234`, `567`.
4. **`N{1,2}`**: unreachable when alternative 3 backtracks as described (see the warning below).
5. **` ? P+ [\r\n/]*`** (punctuation). For `q` in [`p+1` if `text[p]` is U+0020, then `p`]:
   `pe = run(q, P)`; if `pe > q`, match ends at the end of the run of `\r`, `\n`, `/` from `pe`.
6. **`\s* [\r\n]+`**: let `we = run(p, WS)`. If that whitespace run contains a `\r` or `\n`, the
   match ends just after the **last** one.
7. **`\s+ (?!\S)`**: with `we` as above. If `we` is the end of text, match the whole run.
   Otherwise, if the run has 2 or more chars, match all but the last one.
8. **`\s+`**: match the whole run (only reached for a single whitespace char before a
   non-whitespace char that alternatives 1 and 5 did not absorb, e.g. a space before a digit).

Every char is covered by some alternative, so nothing is dropped.

Worked examples (from Appendix A, i.e. this spec's own algorithm):

| Text | Pieces |
| --- | --- |
| `Hello, how are you?` | `Hello` `,` ` how` ` are` ` you` `?` |
| `HTMLParser camelCase HELLO` | `HTMLParser` ` camel` `Case` ` HELLO` |
| `1234567 12 3.14159` | `1` `234` `567` ` ` `12` ` ` `3` `.` `14` `159` |
| `  indented\n\n\tx = 1  \n` | ` ` ` indented` `\n\n` `\tx` ` =` ` ` `1` `  \n` |
| `a//b */\n` | `a` `//` `b` ` */\n` |
| `{"city": "Paris"}` | `{"` `city` `":` ` "` `Paris` `"}` |

**Warning, verify with a golden test.** Alternative 3 depends on the engine backtracking into
`\p{N}{1,3}` when the lookahead fails. I believe `fancy-regex` does this (the same mechanism makes
`\s+(?!\S)` work in OpenAI's cl100k pattern). If it did not, `1234567` would split as `12` `34`
`567` through alternative 4. The presence of the otherwise dead alternative 4 is the reason to
check. See open question 5.

Unicode version: category tables must match the `regex` crate bundled in the reference tiktoken
build. That version is unknown here. Differences only affect characters assigned in recent Unicode
versions. See open question 6.

### 2.2 BPE merge [EXT, consistent with MC]

For each piece, as UTF-8 bytes:

1. If the whole piece is a vocab byte string, emit that single token. **Do this lookup first.**
   The merge loop is not guaranteed to reach the same result.
2. Otherwise start with one part per byte. Repeat: among all adjacent pairs whose concatenation is
   a vocab byte string, pick the one with the **lowest rank**; on ties pick the **leftmost**; merge
   it. Stop when no adjacent pair is in the vocab.
3. Emit `rank + 1000` for each remaining part.

Notes:

- This is tiktoken's `byte_pair_encode`. `FQ/tok/mod.rs:261-293` (`bpe_tiktoken`) is already a
  faithful port, including the whole-piece lookup at line 262.
- A single byte is always in the vocab, so encoding cannot fail.
- Cost is quadratic in piece length. Pieces can be long (a run of thousands of `=` or spaces is
  one piece). [OURS] Cap the cost with a heap or linked-list variant that keeps the same
  lowest-rank, leftmost rule.

### 2.3 Special tokens in input text

- The reference builds tiktoken with `special_tokens={}` (`tekken.py:232`) and calls plain
  `encode` (`tekken.py:484`). Text is **never** scanned for special-token strings. [MC]
- A user who types `[INST]` or `</s>` gets ordinary BPE tokens (`[INST` `]` ...). Control tokens
  can only enter a prompt as ids placed by the renderer. [MC]
- `encode(s, bos, eos)` optionally prepends id 1 and appends id 2 (`tekken.py:486-489`). The
  renderer always calls it with `bos=False, eos=False` and adds control ids itself. [MC]
- The reference `/tokenize`-style plain encode adds BOS (`REF/vllm/tokenizers/mistral.py:400`). [VLLM]

### 2.4 Decoding

- Token id `>= 1000`: its raw bytes. Token id `< 1000`: nothing, under the default `IGNORE` policy
  (`tekken.py:492-518, 644-654`). [MC]
- Text = concatenated bytes, decoded as UTF-8 with U+FFFD for invalid sequences. [EXT: tiktoken
  `decode` uses `errors="replace"`]
- A token may end in the middle of a UTF-8 sequence (2,468 tokens are not valid UTF-8 alone).
  Streaming must buffer bytes and emit only complete characters. The reference does the same by
  switching to byte pieces when it sees U+FFFD (`REF/vllm/tokenizers/mistral.py:550-562`). [VLLM]
  `FQ/server.rs:38-55` (`Detok`) already does this.
- The reference server keeps four special tokens visible to its output parser and drops all
  others: `[TOOL_CALLS]`, `[ARGS]`, `[THINK]`, `[/THINK]`
  (`REF/vllm/tokenizers/mistral.py:466-479, 520-543`). [VLLM]
  [OURS] Do not decode these to text at all. Drive the parser from token ids (section 5).

## 3. Special-token table [FILE]

Complete table. Every id not listed is `<SPECIAL_{id}>` with `is_control: true`:
ids **20-23, 26-31, 38-999**.

| id | string | is_control | Use in this model |
| --- | --- | --- | --- |
| 0 | `<unk>` | true | unused |
| 1 | `<s>` | true | BOS, once at the start of every prompt |
| 2 | `</s>` | true | EOS: ends every finished assistant turn; the stop token |
| 3 | `[INST]` | true | opens a user turn |
| 4 | `[/INST]` | true | closes a user turn |
| 5 | `[AVAILABLE_TOOLS]` | true | opens the tool definitions |
| 6 | `[/AVAILABLE_TOOLS]` | true | closes the tool definitions |
| 7 | `[TOOL_RESULTS]` | true | opens a tool result |
| 8 | `[/TOOL_RESULTS]` | true | closes a tool result |
| 9 | `[TOOL_CALLS]` | true | starts one tool call (emitted by the model) |
| 10 | `[IMG]` | true | one image patch position (`params.json` `image_token_id`) |
| 11 | `<pad>` | true | padding |
| 12 | `[IMG_BREAK]` | true | end of an image row |
| 13 | `[IMG_END]` | true | end of an image |
| 14 | `[PREFIX]` | true | fill-in-the-middle, not used for chat |
| 15 | `[MIDDLE]` | true | fill-in-the-middle, not used for chat |
| 16 | `[SUFFIX]` | true | fill-in-the-middle, not used for chat |
| 17 | `[SYSTEM_PROMPT]` | true | opens a system message |
| 18 | `[/SYSTEM_PROMPT]` | true | closes a system message |
| 19 | `[TOOL_CONTENT]` | true | **not used by v13+** (v7/v11 only) |
| 24 | `[AUDIO]` | true | not used (no audio config in the file) |
| 25 | `[BEGIN_AUDIO]` | true | not used |
| 32 | `[ARGS]` | true | separates tool name from JSON arguments |
| 33 | `[CALL_ID]` | true | **not used by v13+** (v11 only) |
| 34 | `[THINK]` | **false** | opens reasoning |
| 35 | `[/THINK]` | **false** | closes reasoning |
| 36 | `[MODEL_SETTINGS]` | true | opens the settings JSON |
| 37 | `[/MODEL_SETTINGS]` | true | closes the settings JSON |

- `[THINK]` and `[/THINK]` are the only two with `is_control: false` (`TEK:1305904` region).
  1.12.0 never reads `is_control` outside the loader, so its effect is unknown (open question 7).
- The string names match `SpecialTokens` in `MC/tokens/tokenizers/base.py:78-110`.
- Load ids by looking the strings up in the file, not by hard-coding, and fail loudly if one of
  ids 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 32, 34, 35, 36, 37 is missing.

## 4. Prompt rendering

Notation: `<s>` etc. are single control token ids. `enc(x)` is the BPE encoding of text `x` on its
own (section 2), with no BOS/EOS. Each `enc(...)` segment is tokenised independently; BPE never
merges across a control token. All templates below are **[MC]** (1.12.0 v15 path) unless tagged.

### 4.1 Request normalisation (before rendering)

Done by `InstructRequestNormalizerV15` (`MC/protocol/instruct/normalize.py:598-676`):

1. Roles accepted: `system`, `user`, `assistant`, `tool`. Anything else (including `developer`)
   is an error (`MC/protocol/instruct/converters.py:35-44`).
2. Consecutive messages with the same role are merged (`normalize.py:347-377`):
   - user + user: texts joined with `"\n\n"` (`normalize.py:29, 62-68`).
   - assistant + assistant: contents joined with `"\n\n"`, tool calls concatenated
     (`normalize.py:295-330`).
   - system messages are **not** merged; each stays its own block (`normalize.py:490-496`).
   - tool messages are not merged, but see step 5.
3. Inside one message, a list of text parts is joined with `""` (v15 only; older versions used
   `"\n\n"`) (`normalize.py:611, 76-80`). Empty text parts are skipped (`normalize.py:72-73`).
4. Tool-call `arguments` are parsed as JSON and re-serialised with Python `json.dumps(obj,
   ensure_ascii=False)`: separators `", "` and `": "`, key order kept, non-ASCII left raw. If the
   string is empty or null it becomes `{}`. If it is not valid JSON it is kept as is
   (`normalize.py:218-227, 285-290`), and then rendered as a JSON string literal (section 4.5).
5. Tool results that follow one assistant message are reordered to match the order of that
   message's tool calls, matching on `tool_call_id`; unknown ids go last
   (`normalize.py:580-590, 613-623`). Tool content is not JSON-normalised in v7+
   (`normalize.py:469-488`).
6. OpenAI `reasoning` or `reasoning_content` on an assistant message becomes a leading think chunk,
   followed by the text content (`MC/protocol/instruct/messages.py:415-444`). If both fields are
   present they must be equal.
7. Tool definitions: each tool is reduced to `type` and `function{name, description, parameters}`.
   Unknown keys are dropped. Missing `description` becomes `""`, missing `parameters` becomes `{}`
   (`MC/protocol/instruct/tool_calls.py:64-84, 188-205`).

Validation rules worth mirroring (`MC/protocol/instruct/validator.py`):

- Function and tool names must match `^[a-zA-Z0-9_-]{1,64}$` (lines 228, 303).
- Tool call ids and tool message ids must be non-empty and not the string `"null"` (lines 736-745).
  The old "exactly 9 alphanumeric chars" rule (line 52) does **not** apply to v13+.
- Role order: after `system`: system/user/assistant; after `user`: user/assistant/system; after
  `assistant`: assistant/user/tool; after `tool`: tool/assistant/user (lines 401-433).
- The last message must be `user` or `tool`, or an `assistant` with `prefix=true` (lines 435-465).
  The reference server runs the validator in "test" mode (`REF/vllm/tokenizers/mistral.py:242`),
  where this check applies to any conversation of more than one message (lines 489-490).
  A single message must be `user` or `system` (lines 484-486).
- System content must not be null (line 293). Think chunks are rejected in system messages
  (`instruct.py:1464-1469`).

### 4.2 Overall layout

```
<s> M1 M2 ... Mn
```

- Exactly one `<s>` at the start (`instruct.py:89-95, 263`).
- Messages are rendered in their original order. System messages are not hoisted
  (`instruct.py:224-254`).
- There is **no generation-prompt suffix**. The prompt simply ends after the last message
  (`[/INST]` or `[/TOOL_RESULTS]`), and the model starts its reply there.

### 4.3 Per-message templates

| Message | Tokens | Pointer |
| --- | --- | --- |
| system | `[SYSTEM_PROMPT]` enc(content) `[/SYSTEM_PROMPT]` | `instruct.py:939-955` |
| user (not the first user message) | `[INST]` enc(content) `[/INST]` | `instruct.py:527-530` |
| **first** user message | TOOLS SETTINGS `[INST]` enc(content) `[/INST]` | `instruct.py:497-530, 1332` |
| assistant, finished | THINK? enc(content)? CALLS? `</s>` | `instruct.py:1202-1229` |
| assistant with `prefix=true` (last only) | same, without `</s>` | `instruct.py:1226-1227` |
| tool | `[TOOL_RESULTS]` enc(content) `[/TOOL_RESULTS]` | `instruct.py:1367-1392` |

Where:

- **TOOLS** = `[AVAILABLE_TOOLS]` enc(tools_json) `[/AVAILABLE_TOOLS]`, present only when the
  request has a non-empty tool list (`instruct.py:506-515`).
- **SETTINGS** = `[MODEL_SETTINGS]` enc(settings_json) `[/MODEL_SETTINGS]` (section 4.6).
- TOOLS comes before SETTINGS, and both come immediately before the `[INST]` of the **first**
  user message, even when a system message precedes it (`instruct.py:1332`, and the HF template
  generator agrees: `MC/integrations/chat_templates/template_generator.py:1127-1137`).
- **THINK** = `[THINK]` enc(reasoning) `[/THINK]` (`instruct.py:1394-1408`).
- **CALLS** = one group per tool call (section 4.5).
- Empty content emits no tokens: an empty user message is `[INST][/INST]`.
- No whitespace or newline is inserted anywhere between control tokens and text.
- Assistant content given as a plain string has trailing U+0020 spaces stripped (only spaces, not
  newlines) (`instruct.py:591-594`). Content that arrives as a chunk list, which is the case
  whenever reasoning is attached, is **not** stripped (`instruct.py:1217-1223`).
- Tool message: `name` and `tool_call_id` are **not** rendered. Only the content is
  (`instruct.py:1387-1391`).
- If the conversation has no user message at all, TOOLS and SETTINGS are never emitted
  (they only hang off the first user message). [MC, edge case]

### 4.4 Tool definitions JSON

`tools_json` = Python `json.dumps(list, ensure_ascii=False)` of the normalised tools
(`instruct.py:507-508`). Byte-exact shape:

```
[{"type": "function", "function": {"name": "get_weather", "description": "Get the weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
```

- Key order: `type`, `function`; inside `function`: `name`, `description`, `parameters`.
- `strict` is excluded. `parameters` keeps the client's key order and content verbatim.
- Separators are `", "` and `": "`. Non-ASCII is not escaped.
- `FQ/json.rs:84-96` (`py_dumps`) already produces this formatting.

### 4.5 Tool calls and tool results

One tool call (`instruct.py:1352-1365`):

```
[TOOL_CALLS] enc(name) [ARGS] enc(args_json)
```

- Several calls in one assistant message are simply concatenated, each with its own
  `[TOOL_CALLS]`. There is no separator and no closing token.
- `args_json` = `json.dumps(parsed_arguments, ensure_ascii=False)` (`instruct.py:1363`). For the
  usual object this is e.g. `{"city": "Paris"}`. If the arguments string was not valid JSON, the
  raw string is dumped as a JSON string literal (quoted and escaped) (`instruct.py:534-538`).
- **Call ids are not tokenised**, neither `[CALL_ID]` in calls nor ids in results
  (`instruct.py:1324-1330`). Ids are used only for validation and result reordering.
- A full assistant turn with reasoning, text and a call:
  `[THINK]` enc(r) `[/THINK]` enc(text) `[TOOL_CALLS]` enc(name) `[ARGS]` enc(args) `</s>`.

Tool result (`instruct.py:1367-1392`):

```
[TOOL_RESULTS] enc(content) [/TOOL_RESULTS]
```

- Content is the raw string the client sent. It is not wrapped, not re-serialised.
- One block per tool message, in tool-call order (section 4.1 step 5).
- After the last tool result the prompt ends and the model continues.

### 4.6 `reasoning_effort` and the settings block

- Request field: top-level `reasoning_effort` (`MC/protocol/instruct/request.py:160`). The
  reference server forwards it to the tokenizer (`REF/vllm/tokenizers/mistral.py:428-429`).
- Allowed values for this model: `"low"`, `"high"`, `"max"`. Default when omitted: `"high"`
  (`TEK:1310738` onward; resolution logic `MC/tokens/tokenizers/model_settings_builder.py:74-88`).
  There is **no** `"none"` value for this model; a value outside the list is rejected
  (`model_settings_builder.py:161-170`).
- Encoding (`instruct.py:1447-1462`):

  ```
  [MODEL_SETTINGS] enc('{"reasoning_effort": "high"}') [/MODEL_SETTINGS]
  ```

  The JSON is `json.dumps(settings, ensure_ascii=False, sort_keys=True)` with null fields dropped,
  so there is one space after the colon and none elsewhere. The HF template generator in the same
  package builds the identical string (`template_generator.py:505-508`).
- Because the default is `"high"`, the block is **always present** for this model.
- Mapping of values to ids, per Appendix A (unverified against tiktoken):
  `{"reasoning_effort": "X"}` = `3745 69242 1322 7435 1719 1449 1557 1418 <X> 23665` with
  `<X>` = 2358 (`low`), 34037 (`high`), 5332 (`max`).
- **Conflict to resolve:** the fork README says the default is `"low"` when omitted
  (`REF/README.md:229`). The model card says `High (default)` (`CARD:87, 101`) and the tokenizer
  file says `"high"`. [OURS] Use `"high"`. See open question 3.
- **[INF] `json_schema` setting.** The file declares a second setting, `json_schema`. The reference
  server passes `response_format` (JSON object or JSON schema) into the tokenizer call
  (`REF/vllm/renderers/mistral.py:61-70`). My reading: in mistral_common 2.x a requested JSON
  schema is written into the same block, giving
  `{"json_schema": {...}, "reasoning_effort": "high"}` (keys sorted), and omitted otherwise. None
  of this is in 1.12.0. Do not implement it until checked (open question 2).
- [OURS] Lenient aliases for clients: `minimal`/`none`/`off` to `low`, `medium` to `high`,
  `xhigh` to `max`. The reference would reject these.

### 4.7 Reasoning in history

- Reasoning attached to a past assistant message is rendered as
  `[THINK]` enc(reasoning) `[/THINK]` before the content (`instruct.py:763-764, 1394-1408`).
- The text is not trimmed.
- The library renders whatever the client sends, for every turn. It does not strip reasoning from
  older turns. Whether Mistral's own clients resend reasoning is unknown (open question 13).
- An unclosed think chunk (`closed=false`, only reachable through the chunk API with
  `prefix=true`) omits `[/THINK]`, letting the model continue its reasoning
  (`instruct.py:1406-1407`).

### 4.8 Token-exact examples

Ids computed with Appendix A. Control ids are exact [FILE]. Text ids are provisional (not checked
against tiktoken).

**(a) Simple user turn, default effort**

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST]
```
```
1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
3, 14603, 1460, 1032, 1050, 1043, 1050, 1063, 4
```

**(b) System + multi-turn, effort low**

```
<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST]The answer is 4.</s>[INST]And 3+3?[/INST]
```
```
1, 17, 8683, 1907, 1263, 30469, 23605, 1046, 18,
36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37,
3, 14603, 1460, 1032, 1050, 1043, 1050, 1063, 4,
2599, 5873, 1460, 1032, 1052, 1046, 2,
3, 6890, 1032, 1051, 1043, 1051, 1063, 4
```

**(c) Tools + assistant tool call + tool result, then continuation**

```
<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get the weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]{"temp_c": 18}[/TOOL_RESULTS]
```
```
1, 5, <59 tool-json ids>, 6,
36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
3, 54892, 1320, 13125, 1063, 4,
9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665, 2,
7, 3745, 10338, 3004, 1557, 1032, 2023, 1125, 8
```
(101 tokens in total; the model's next reply starts after id 8.)

**(d) Assistant turn with reasoning in history, effort max**

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST][THINK]Simple sum.[/THINK]The answer is 4.</s>[INST]And 3+3?[/INST]
```
```
1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37,
3, 14603, 1460, 1032, 1050, 1043, 1050, 1063, 4,
34, 35687, 4592, 1046, 35, 2599, 5873, 1460, 1032, 1052, 1046, 2,
3, 6890, 1032, 1051, 1043, 1051, 1063, 4
```

**(e)** Effort encoding: section 4.6.

**(f) Generation start.** The prompt ends at `[/INST]` (id 4) or `[/TOOL_RESULTS]` (id 8). Nothing
is pre-filled. The model emits, in order [INF from the grammar in
`MC/guidance/data/think_grammar.lark.jinja:17-29` and the parser config, not observed]:

```
( [THINK] reasoning [/THINK] )?  content?  ( [TOOL_CALLS] name [ARGS] json )*  </s>
```

Whether a think block appears at every effort level, including `low`, is not known
(open question 4). The parser must accept both.

**(g) Stop tokens.** Only EOS, id 2 (`REF/vllm/tokenizers/mistral.py:318-320`). The model
directory has no generation config listing others. [OURS] Also stop, as a safety net, if the model
emits `[INST]` (3), `[SYSTEM_PROMPT]` (17), `[TOOL_RESULTS]` (7), `[AVAILABLE_TOOLS]` (5) or
`[MODEL_SETTINGS]` (36): these can only start a turn that is not the assistant's.

### 4.9 Images (layout only)

- An image is `[IMG]` x `w`, then `[IMG_BREAK]`, repeated for `h` rows, with the final
  `[IMG_BREAK]` replaced by `[IMG_END]` (`MC/tokens/tokenizers/image.py:289-290`).
- `w = (W - 1) // 28 + 1`, `h = (H - 1) // 28 + 1` after scaling the image down so that neither
  side exceeds 1540 px (`image.py:255-269`; 28 = patch 14 x merge 2). Maximum 55 x 55.
- Image tokens sit inside the user turn, in chunk order. A single trailing image after text-only
  chunks is moved to the front (`instruct.py:780-790`).
- The vision path itself is out of scope here.

## 5. Output parsing

Source: the parser configuration in `REF/vllm/parser/mistral.py:176-295`. The generic
`ParserEngine` base class it plugs into is **not** in `ref/`, so behaviours named only by a flag
are marked [INF].

### 5.1 State machine

States: `CONTENT` (initial), `REASONING`, `TOOL_NAME`, `TOOL_ARGS`. Events are token ids.

| State | Token | Next state | Effect |
| --- | --- | --- | --- |
| CONTENT | `[THINK]` 34 | REASONING | none |
| REASONING | `[THINK]` 34 | REASONING | ignored (duplicate) |
| REASONING | `[/THINK]` 35 | CONTENT | reasoning ends |
| CONTENT | `[/THINK]` 35 | CONTENT | ignored (stray) |
| REASONING | `[TOOL_CALLS]` 9 | TOOL_NAME | reasoning ends, new call starts |
| CONTENT | `[TOOL_CALLS]` 9 | TOOL_NAME | new call starts |
| TOOL_NAME | `[ARGS]` 32 | TOOL_ARGS | name is final |
| TOOL_NAME | text containing `{` | TOOL_ARGS | fallback: name ends before `{`, and `{` starts the arguments |
| TOOL_ARGS | `[TOOL_CALLS]` 9 | TOOL_NAME | current call ends, next call starts |
| any | `</s>` 2 | end | close whatever is open |

(`REF/vllm/parser/mistral.py:221-290`.) Text tokens go to the current state's buffer:
reasoning, content, tool name, or tool arguments.

- The stream starts in CONTENT, not in reasoning. The model opens reasoning itself with `[THINK]`.
- There is no transition out of TOOL_ARGS except another `[TOOL_CALLS]` or the end. Text after
  the arguments' closing brace is discarded (see 5.2).
- Any other special token in the output produces no text (section 2.4).

### 5.2 Tool-call wire format

```
[TOOL_CALLS]name[ARGS]{"json": "object"}
```

(`REF/vllm/tool_parsers/mistral_tool_parser.py:21-26`.)

- **Name**: the text between `[TOOL_CALLS]` and `[ARGS]`. The reference grammar allows up to 8
  whitespace chars after `[TOOL_CALLS]`, after `[ARGS]`, and after the JSON
  (`MC/guidance/grammar_factory.py:86`, `think_grammar.lark.jinja:31`). [OURS] Trim whitespace
  around the name.
- **Arguments**: take the first complete JSON value in the argument text and drop anything after
  it. Empty text becomes `{}`. If no complete JSON value parses, return the stripped raw text
  (`REF/vllm/parser/mistral.py:960-975`).
- **Call id**: the model never emits one. The server invents a random 9-character id from
  `[A-Za-z0-9]` (`REF/vllm/parser/mistral.py:92-96, 521-524`). On later requests any non-empty id
  other than `"null"` is accepted (section 4.1).
- A call with an empty name is still returned, so the client sees the malformed output
  (`REF/vllm/parser/mistral.py:915-919`).
- Parallel calls: repeated `[TOOL_CALLS]...` groups, index 0, 1, 2 in order.
- `finish_reason` is `tool_calls` when at least one call was parsed, else `stop` (EOS) or
  `length`. [EXT, standard OpenAI behaviour]

### 5.3 Reasoning versus content

- Reasoning = text between `[THINK]` and `[/THINK]` (or up to `[TOOL_CALLS]` / end if never
  closed). The reference returns it in `message.reasoning` (`REF/README.md:216`; the model card's
  client reads `delta.reasoning`, `CARD:339`). Our Qwen server uses `reasoning_content`
  (`FQ/server.rs:182, 286`). [OURS] Emit both field names.
- Flags set by the reference config (`REF/vllm/parser/mistral.py:291-294`), exact semantics [INF]:
  - `strip_trailing_reasoning_whitespace`: trailing whitespace of the reasoning text is removed.
  - `drop_whitespace_only_content_before_tools`: if the content before the first tool call is only
    whitespace, it is dropped.
  - `stream_arg_deltas`: argument text is streamed as it arrives.
- If a request ends at `max_tokens` inside `[THINK]`, the reply has reasoning and empty content.

### 5.4 Streaming considerations

- Feed the parser token ids, not decoded text. Control tokens then cannot be confused with user
  text that happens to spell `[THINK]`.
- Keep one UTF-8 holdback buffer per output channel, and flush it at every state change. A
  multi-byte character cannot straddle a control token in valid output, but a flush keeps the
  channels clean if it does.
- Reasoning: to honour the trailing-whitespace rule while streaming, hold back a trailing run of
  whitespace until the next non-whitespace text arrives (emit it then) or reasoning ends (drop it).
- Content: hold back leading whitespace-only content until non-whitespace text arrives (emit) or a
  tool call starts (drop).
- Tool name: buffer until `[ARGS]` (or the `{` fallback), then send one delta with `index`, `id`,
  `type: "function"` and `function.name`. Then stream `function.arguments` deltas.
- Arguments: to honour "first JSON value only", track brace/bracket depth and string/escape state;
  stop forwarding argument text once the top-level value closes.
- Speculative decoding (the model's MTP head, or our draft path) may hand over several tokens per
  step. Run them through the state machine one at a time.
- The reference constrains sampling with a grammar on every chat request when the tokenizer
  supports it (`REF/vllm/parser/mistral.py:433-459`): think block optional and first, tool names
  and JSON well-formed, forced tool calls for `tool_choice` required/named. We have no grammar
  engine, so our parser will see malformed output the reference never does: stray text after
  arguments, unknown tool names, truncated JSON. It must degrade gracefully (open question 9).

## 6. Sampling defaults

- Recommended by the model card: **temperature 1.0, top_p 1.0, min_p 0.005** (`CARD:111, 233`).
- The fork README adds that lower `top_p` such as 0.95 "increase[s] the chance of endless
  generations", and that `min_p` is not a server default so it must be sent with each request
  (`REF/README.md:228`).
- No top_k is recommended. Treat it as off.
- **min_p** [EXT, vLLM definition]: after temperature scaling and softmax, let `p_max` be the
  largest token probability. Remove every token with probability below `min_p * p_max`, then
  renormalise and sample. With 0.005, a token survives only if it is at least 0.5% as likely as
  the top token. The cut adapts: it is tight when the model is confident and loose when it is not.
- With temperature 1.0 and top_p 1.0 the order of min_p relative to the other filters does not
  matter. With other settings it does (open question 14).
- [OURS] Make these the server defaults for this model, since most clients will not send `min_p`.

## 7. Gap list against the existing engine

### 7.1 Reusable as is

| Piece | Where |
| --- | --- |
| tiktoken-style BPE merge, with whole-piece lookup | `FQ/tok/mod.rs:261-293` |
| Per-piece encode cache | `FQ/tok/mod.rs:295-326` |
| Base64 decoder | `FQ/tok/mod.rs:115-137` |
| Unicode range lookup and L / M / N tables (Unicode 15.0.0) | `FQ/tok/mod.rs:10-17`, `FQ/tok/unicode_tables.rs:1-4` |
| `decode_bytes` (id to bytes table) | `FQ/tok/mod.rs:359-361` |
| Streaming UTF-8 holdback (`Detok`) | `FQ/server.rs:38-55` |
| JSON value type, parser, Python-style `py_dumps` and string escaping | `FQ/json.rs:84-113` |
| HTTP server, SSE framing, `Engine` trait, `GenRequest` | `FQ/server.rs:13-21, 94-131` |
| The idea of rendering to segments so user text can never become control tokens | `FQ/chat.rs:15-19` |

### 7.2 Must be new or changed

**Tokenizer**

1. A `tekken.json` loader: `config`, base64 `vocab`, `special_tokens`; ids offset by 1000.
   `load_tiktoken` (`FQ/tok/mod.rs:163-219`) reads a different file format and hard-codes Qwen's
   276 trailing specials (line 190).
2. A new pre-tokeniser matcher for the 8 alternatives in section 2.1. The current `match_at`
   (`FQ/tok/mod.rs:70-97`) implements the Qwen pattern: contractions, one digit per piece, no case
   split, different punctuation class.
3. New Unicode tables for the subcategories Lu, Lt, Lm, Lo, Ll. Only L, M, N exist today.
4. No NFC for this tokenizer (the tiktoken path already skips it, `FQ/tok/mod.rs:329-331`).
5. `encode()` (`FQ/tok/mod.rs:338-353`) scans text for literal special strings starting with `<`.
   That must never run for Tekken. Mistral specials are placed by id only.
6. Special ids must decode to empty bytes. Today `id_to_bytes` holds the special strings
   (`FQ/tok/mod.rs:205-207`), so a stray control token would leak into the text.
7. `/tokenize` (`FQ/server.rs:121-130`) should prepend BOS to match the reference.

**Chat renderer** (all of `FQ/chat.rs` is Qwen-specific)

8. New renderer per section 4. The segment type should become "control id" or "text", instead of
   text plus an `allow_special` flag.
9. Settings block instead of Qwen's "Reasoning effort is set to X." system turn
   (`FQ/chat.rs:157-161`); effort values `low / high / max`, no "off".
10. No generation prompt. Qwen appends `<|im_start|>assistant\n<think>` (`FQ/chat.rs:234-240`).
11. Tools as one JSON array before the first user turn, not inside a system message.
12. Tool calls as `[TOOL_CALLS]name[ARGS]json`; results as `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
13. Normalisation rules of section 4.1: same-role merging, tool-result reordering, argument
    re-serialisation, `developer` role handling (Qwen maps it to system, `FQ/chat.rs:92`; the
    Mistral reference rejects it, so mapping it is our choice).
14. Reasoning in history is rendered untrimmed; Qwen strips it (`FQ/chat.rs:192`) and always emits
    the think tags.

**Server and output parsing**

15. The reply does not start inside a think block. `in_think = thinking` (`FQ/server.rs:161`) must
    become "start in content, enter reasoning on id 34".
16. Think end is id 35; the newline skipping after it (`skip_nl`, `FQ/server.rs:184-188`) is a
    Qwen habit and should go.
17. Tool calls are found by token id, not by scanning text for `<tool_call>`
    (`FQ/server.rs:197-225`). `FQ/tools.rs` (Qwen XML and JSON blocks, schema-typed values) is not
    reusable; the new parser is the small state machine of section 5.
18. Tool call ids: 9 random alphanumerics for parity (today `call_` + 24 hex, `FQ/tools.rs:100`).
    Either format is accepted back by v13+ rules.
19. Stop ids: `[2]`, plus the optional safety set of section 4.8 (g).
20. `GenRequest.think_end` (`FQ/server.rs:14-15`) assumes generation begins inside thinking. The
    repetition guard it enables needs a new trigger (seeing id 34).
21. Sampling: add `min_p` to `GenRequest` (`FQ/server.rs:13`) and the sampler; change defaults
    from top_p 0.95 / top_k 20 (`FQ/server.rs:148-149`) to top_p 1.0 / top_k off / min_p 0.005.
22. The sampler only ever considers the top 64 logits when top_k is off (`FQ/engine.rs:448`).
    With min_p 0.005 and a flat distribution, more than 64 tokens can survive. This is a fidelity
    gap to size before shipping.

## 8. Open questions and unverified points

1. **mistral_common 2.x not available.** All prompt-format claims rest on 1.12.0's v15 path, which
   cannot load this file (section 0). Pointers: `REF/README.md:92`,
   `MC/tokens/tokenizers/model_settings_builder.py:187`, `MC/protocol/instruct/request.py:67-80`.
   Best fix: read `tokens/tokenizers/instruct.py`, `model_settings_builder.py` and
   `protocol/instruct/normalize.py` from the 2.0.0rc1 source.
2. **`json_schema` setting.** How a JSON schema or JSON-object response format is written into the
   prompt is inferred only (`TEK:1310738` onward, `REF/vllm/renderers/mistral.py:61-70`).
3. **Default effort.** `high` per tokenizer file and model card (`CARD:87, 101`); `low` per fork
   README (`REF/README.md:229`). The 2.x builder logic would settle it.
4. **Does the model open a think block at every effort level?** Not observable without running it.
   The grammar makes it optional (`MC/guidance/data/think_grammar.lark.jinja:18`).
5. **Digit grouping.** `1234567` as `1|234|567` (backtracking) or `12|34|567` (no backtracking).
   Needs one golden encode from real tiktoken. Pattern at `TEK:3`.
6. **Unicode version** of the reference regex engine's category tables. Ours are 15.0.0
   (`FQ/tok/unicode_tables.rs:1`).
7. **`is_control: false`** on `[THINK]` / `[/THINK]`: meaning in 2.x unknown. 1.12.0 ignores the
   flag (`MC/tokens/tokenizers/tekken.py:61-66` is the only mention).
8. **`ParserEngine` base class** is not in `ref/`. Unknown: the meaning of `wait_for_reasoning`
   (`REF/vllm/parser/mistral.py:253`), exact whitespace trimming, tool-name validation
   (`_is_valid_tool_name`, line 919).
9. **Grammar-constrained decoding.** The reference applies it per request
   (`REF/vllm/parser/mistral.py:433-459`); the function it calls, `get_grammar_for_chat_request`,
   does not exist in 1.12.0. How much the model relies on the constraint for well-formed tool
   calls is unknown.
10. **`MistralCommonBackend`** (the `transformers` class the fork calls,
    `REF/vllm/tokenizers/mistral.py:33, 430-441`) was not available. Any preprocessing it adds
    (id truncation, `continue_final_message` handling) is unverified. `truncate_tool_call_ids`
    exists in the fork (`REF/vllm/tokenizers/mistral.py:89-116`) but nothing in the files read
    calls it.
11. **Tokenizer naming.** Card says "n4-v6" (`CARD:85`), file says `v15` (`TEK:7`).
12. **`num_vocab_tokens`** is 262144 but the list has 261144 entries (`TEK:4`). Harmless; noted.
13. **Reasoning in history.** Whether clients are expected to send past reasoning back, and
    whether quality differs, is unknown. The renderer accepts both.
14. **min_p order** relative to temperature / top_p in the fork's sampler was not read (not among
    the provided files). Irrelevant at the recommended settings.
15. **Extra stop tokens.** None found; only EOS (`REF/vllm/tokenizers/mistral.py:318-320`).
16. **Python JSON parity** for tool arguments: float formatting (`repr`), duplicate keys, very
    large ints. `FQ/json.rs:61-82` covers floats; duplicates and big ints were not checked.
17. **All text token ids in this document** are from my own model of the algorithm, not tiktoken.

## Appendix A. Reference model used for the example ids

Pure Python, standard library only (`unicodedata` 15.0.0). It is my implementation of sections
1.4, 2.1 and 2.2, not the reference code. Use it to cross-check the Rust port, then replace it
with golden vectors from real tiktoken when available.

```python
import json, base64, unicodedata
WS = {0x9,0xA,0xB,0xC,0xD,0x20,0x85,0xA0,0x1680,0x2028,0x2029,0x202F,0x205F,0x3000} | set(range(0x2000,0x200B))
cat = unicodedata.category
def is_ws(c): return ord(c) in WS
def is_L(c): return cat(c)[0] == 'L'
def is_N(c): return cat(c)[0] == 'N'
def is_U(c): k = cat(c); return k in ('Lu','Lt','Lm','Lo') or k[0] == 'M'
def is_W(c): k = cat(c); return k in ('Ll','Lm','Lo') or k[0] == 'M'
def is_X(c): return c not in '\r\n' and not is_L(c) and not is_N(c)
def is_P(c): return not is_ws(c) and not is_L(c) and not is_N(c)
def run(s, i, f):
    while i < len(s) and f(s[i]): i += 1
    return i
def match_at(s, p):
    n = len(s)
    starts = ([p + 1] if is_X(s[p]) else []) + [p]
    for q in starts:                                   # alt 1: X? U* W+
        ue = run(s, q, is_U)
        for k in range(ue, q - 1, -1):
            we = run(s, k, is_W)
            if we > k: return we
    for q in starts:                                   # alt 2: X? U+ W*
        ue = run(s, q, is_U)
        if ue > q: return run(s, ue, is_W)
    if is_N(s[p]):                                     # alt 3 (alt 4 unreachable)
        cnt = run(s, p, is_N) - p
        return p + ((cnt - 1) % 3) + 1
    for q in ([p + 1] if s[p] == ' ' else []) + [p]:   # alt 5: space? P+ [\r\n/]*
        pe = run(s, q, is_P)
        if pe > q: return run(s, pe, lambda c: c in '\r\n/')
    we = run(s, p, is_ws)
    for k in range(we - 1, p - 1, -1):                 # alt 6: \s*[\r\n]+
        if s[k] in '\r\n': return k + 1
    if we == n: return we                              # alt 7: \s+(?!\S)
    if we - p >= 2: return we - 1
    return we                                          # alt 8: \s+
def pieces(s):
    out, p = [], 0
    while p < len(s):
        e = match_at(s, p); out.append(s[p:e]); p = e
    return out
class Tek:
    def __init__(self, path):
        d = json.load(open(path, 'rb'))
        self.ns = d['config']['default_num_special_tokens']
        inner = d['config']['default_vocab_size'] - self.ns
        self.bytes = [base64.b64decode(x['token_bytes']) for x in d['vocab'][:inner]]
        self.rank = {b: i for i, b in enumerate(self.bytes)}
    def bpe(self, b):
        if b in self.rank: return [self.rank[b]]
        parts = [bytes([x]) for x in b]
        while True:
            best = None
            for i in range(len(parts) - 1):
                r = self.rank.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best[0]): best = (r, i)
            if best is None: break
            i = best[1]; parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.rank[x] for x in parts]
    def enc(self, s):
        return [t + self.ns for pc in pieces(s) for t in self.bpe(pc.encode('utf-8'))]
```

More single-string vectors from this model (ids already include the +1000 offset):

| Text | ids |
| --- | --- |
| `Hello, how are you?` | 21424, 1044, 4087, 1907, 2072, 1063 |
| ` Hello` | 56163 |
| `HTMLParser camelCase HELLO` | 14531, 18396, 132857, 11723, 1511, 86072 |
| `1234567 12 3.14159` | 1049, 16557, 28299, 1032, 1690, 1032, 1051, 1046, 1963, 19286 |
| `日本語のテキスト` | 238579, 5760, 248257 |
| `[INST]<s>[THINK]` (as user text) | 1091, 213975, 96176, 1115, 97437, 10339, 46300, 1093 |
| `get_weather` | 1751, 1095, 45333 |
| `{"city": "Paris"}` | 3745, 27348, 1557, 1418, 65852, 23665 |
| `🙂 emoji\r\nCRLF` | 9895, 1153, 1130, 119172, 1013, 1010, 1067, 11099, 1070 |
