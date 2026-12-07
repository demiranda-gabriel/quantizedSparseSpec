"""Terminal front end of the demo: the full model and the accelerated one answer the same prompt side by side.

Run on any node that sees the project directory (a login node is fine; it uses no GPU):
    code/envs/hf/.venv/bin/python code/demo/tui.py --session results/demo/session
Type a message to chat, or a command:
    /math         the 8 benchmark problems that every measured run solved within the length limit
    /math easy i  the same 8, showing problem i (1-8) instead of the first
    /math N       benchmark problem N (0-59) and the 7 after it, whatever the outcome; /math random picks N
    /cap N|max    maximum answer length in tokens (default: max, about 8000, what 8 requests fit on one 40 GB GPU)
    /think on|off let the model reason before answering (chat only; default on)
    /reset        forget the conversation        /quit  leave (engines keep running)        /stop  shut the engines down
Each turn is a batch of 8 requests, as in the poster's headline setting. The panes show request 1 of 8; the speed
is the total over the 8. In chat the 8 requests are 8 samples of the same prompt; in /math they are 8 problems.
"""
import argparse, curses, json, locale, os, random, re, textwrap, time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SIDES = (('base', 'Full model (16-bit weights, full attention)'), ('fast', '4-bit + sparse draft (k=7), verified by the full model'))


class Side:
    def __init__(self, session, name, title, tokenizer):
        self.dir = session / name; self.name = name; self.title = title; self.tok = tokenizer; self.clear()

    def clear(self):
        self.path = None; self.offset = 0; self.ids = []; self.text = ''; self.dirty = False
        self.t = 0.; self.all = 0; self.start = None; self.done = None; self.error = None

    def begin(self, turn): self.clear(); self.path = self.dir / ('turn_%s.jsonl' % turn)

    def status(self):
        try: return json.loads((self.dir / 'status.json').read_text())
        except Exception: return dict(state='not started')

    def poll(self):
        if self.path is None or not self.path.exists(): return
        with self.path.open() as f:
            f.seek(self.offset); chunk = f.read()
        if '\n' not in chunk: return
        chunk = chunk[:chunk.rindex('\n') + 1]; self.offset += len(chunk.encode())
        for line in chunk.splitlines():
            row = json.loads(line); event = row.get('event')
            if event == 'start': self.start = row
            elif event == 'done': self.done = row
            elif event == 'error': self.error = row['error']
            else:
                self.t = row['t']; self.all = row['all']
                if row['ids']: self.ids += row['ids']; self.dirty = True
        if self.dirty: self.text = self.tok.decode(self.ids, skip_special_tokens=True); self.dirty = False

    @property
    def rate(self):
        if self.done: return self.done['tokens_per_second']
        return self.all / self.t if self.t > 0 else 0.

    def headline(self):
        if self.error: return 'ERROR ' + self.error
        if self.done:
            d = self.done; s = '%.0f tok/s  |  %d tokens in %.1f s  |  done' % (d['tokens_per_second'], d['tokens_all'], d['seconds'])
            if d['finish'] == 'cap': s += ' (cut at the length limit)'
            elif 'correct' in d: s += '  |  answer %s is %s' % (str(d['answer'])[:20], 'CORRECT' if d['correct'] else 'wrong')
            if 'correct' in d: s += '  |  %d of %d problems correct' % (d['correct_all'], d['graded'])
            if d.get('tokens_per_round'): s += '  |  %.1f tokens per round' % d['tokens_per_round']
            return s
        if self.start: return '%.0f tok/s  |  %d tokens in %.1f s  |  generating' % (self.rate, self.all, self.t) + (' (request 1 finished; others running)' if self.ids and self.ids[-1] in (151643, 151645) else '')
        return 'engine: ' + self.status().get('state', '?')


# The 8 problems of the poster's workload that all 82 runs of Qwen3-8B with answers up to 8,192 or 16,384 tokens solved
# (every draft type and the full model), ordered by the longest answer seen: 1,952 to 5,560 tokens.
EASY = ['math500:test/prealgebra/%s.json' % n for n in ('1298', '996', '1238')] + ['math500:test/algebra/2789.json',
        'math500:test/number_theory/847.json', 'math500:test/geometry/795.json', 'math500:test/geometry/1108.json',
        'math500:test/algebra/1547.json']

def question(tokenizer, ids):
    text = tokenizer.decode(ids, skip_special_tokens=False)
    found = re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', text, flags=re.S)
    return found[-1].strip() if found else text


def wrap(text, width):
    lines = []
    for paragraph in text.split('\n'):
        lines += textwrap.wrap(paragraph, width, replace_whitespace=False, drop_whitespace=False) or ['']
    return lines


def send(session, row):
    requests = session / 'requests'; requests.mkdir(parents=True, exist_ok=True)
    index = len(list(requests.glob('[0-9][0-9][0-9][0-9].json')))
    tmp = requests / ('.%04d.tmp' % index); tmp.write_text(json.dumps(row)); tmp.rename(requests / ('%04d.json' % index))


def draw(screen, sides, prompt, typed, note):
    screen.erase(); height, width = screen.getmaxyx(); half = (width - 3) // 2
    def put(y, x, text, attr=0):
        if 0 <= y < height and x < width:
            try: screen.addstr(y, x, text[:max(0, width - x - 1)], attr)
            except curses.error: pass
    put(0, 0, ' Lossless acceleration with quantized sparse self-speculative decoding - live, Qwen3-8B, one A100 per side '.center(width - 1), curses.A_REVERSE)
    shown = wrap('Prompt: ' + prompt, width - 2)[:3] if prompt else []
    for i, line in enumerate(shown): put(1 + i, 1, line, curses.A_BOLD)
    top = 2 + len(shown); body = height - top - 6
    for n, side in enumerate(sides):
        x = 1 + n * (half + 2)
        put(top, x, side.title[:half], curses.A_BOLD | curses.color_pair(1 + n)); put(top + 1, x, side.headline()[:half], curses.color_pair(1 + n))
        lines = wrap(side.text, half)
        thinking = '</think>' not in side.text and '<think>' in side.text
        for i, line in enumerate(lines[-body:] if body > 0 else []): put(top + 3 + i, x, line, curses.A_DIM if thinking else 0)
    for y in range(top, height - 3): put(y, half + 1, '|', curses.A_DIM)
    base, fast = sides
    if base.rate > 0 and fast.rate > 0:
        put(height - 3, 1, 'Speedup: %.2fx   (%.0f vs %.0f tokens per second, total over the 8 requests of the batch)' % (fast.rate / base.rate, fast.rate, base.rate), curses.A_BOLD | curses.color_pair(3))
    put(height - 2, 1, note, curses.A_DIM); put(height - 1, 1, '> ' + typed); screen.refresh()


def interactive(screen, a, sides, tokenizer):
    curses.curs_set(1); screen.timeout(60); curses.start_color(); curses.use_default_colors()
    for i, colour in enumerate((curses.COLOR_CYAN, curses.COLOR_GREEN, curses.COLOR_YELLOW)): curses.init_pair(i + 1, colour, -1)
    typed = ''; prompt = ''; cap = a.cap; thinking = True; turn = 0; busy = False
    note = 'Type a message, or /math, /math N, /cap N, /think on|off, /reset, /quit, /stop'
    while True:
        for side in sides: side.poll()
        if busy and all(s.done or s.error for s in sides): busy = False
        if busy and not prompt and sides[0].start: prompt = question(tokenizer, sides[0].start['prompt_ids'])
        draw(screen, sides, prompt, typed, note)
        try: key = screen.get_wch()
        except curses.error: continue
        if key in ('\n', '\r', curses.KEY_ENTER):
            line = typed.strip(); typed = ''
            if not line: continue
            if line == '/quit': return
            if line == '/stop': send(a.session, dict(id='stop', mode='quit')); return
            if line.startswith('/cap'):
                try: v = line.split()[1]; cap = 8192 if v == 'max' else int(v); note = 'Answer length limit: %s tokens' % ('the maximum the GPU holds, about 8000,' if cap >= 8192 else cap)
                except Exception: note = 'Usage: /cap N  or  /cap max'
                continue
            if line.startswith('/think'): thinking = line.split()[-1] != 'off'; note = 'Reasoning before the answer: %s' % ('on' if thinking else 'off'); continue
            if busy: note = 'Still generating; wait for both sides to finish.'; continue
            if any(s.status().get('state') != 'ready' for s in sides): note = 'Engines are not ready yet: ' + ', '.join('%s %s' % (s.name, s.status().get('state')) for s in sides); continue
            if line == '/reset': send(a.session, dict(id='reset', mode='reset')); prompt = ''; [s.clear() for s in sides]; note = 'Conversation cleared.'; continue
            turn += 1; ident = '%d_%d' % (int(time.time()), turn)
            if line == '/math' or line.startswith('/math easy'):
                parts = line.split(); n = (int(parts[2]) - 1) % 8 if len(parts) > 2 and parts[2].isdigit() else 0
                row = dict(id=ident, mode='math', problem=0, ids=EASY[n:] + EASY[:n], cap=cap); prompt = ''
                note = 'The 8 problems that all 82 measured runs solved (longest answer seen: 5,560 tokens); showing number %d.' % (n + 1)
            elif line.startswith('/math'):
                parts = line.split(); n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else random.randrange(60)
                row = dict(id=ident, mode='math', problem=n, cap=cap); prompt = ''; note = 'Benchmark problem %d and the 7 after it, as one batch of 8.' % n
            elif line.startswith('/'): note = 'Unknown command.'; continue
            else: row = dict(id=ident, mode='chat', text=line, cap=cap, thinking=thinking); prompt = line; note = '8 samples of this prompt as one batch; showing sample 1.'
            for s in sides: s.begin(ident)
            send(a.session, row); busy = True
        elif key in (curses.KEY_BACKSPACE, '\x7f', '\b'): typed = typed[:-1]
        elif isinstance(key, str) and key.isprintable(): typed += key


def plain(a, sides, tokenizer):
    """Follow the latest turn without a full-screen interface (used for testing)."""
    if a.check:   # send the default /math turn ourselves
        if any(s.status().get('state') != 'ready' for s in sides): raise SystemExit('Engines are not ready: ' + ', '.join('%s %s' % (s.name, s.status().get('state')) for s in sides))
        a.follow = 'check_%d' % int(time.time()); send(a.session, dict(id=a.follow, mode='math', problem=0, ids=EASY, cap=a.cap))
    for s in sides: s.begin(a.follow)
    while not all(s.done or s.error for s in sides):
        for s in sides: s.poll()
        print(' | '.join('%s: %s' % (s.name, s.headline()) for s in sides), flush=True); time.sleep(a.interval)
    for s in sides:
        print('\n===== %s =====\n%s\n%s' % (s.title, s.headline(), s.text[-a.tail:]))
    if not all(s.done for s in sides): raise SystemExit('CHECK FAILED: an engine reported an error (see <session>/<side>/worker.log)')
    print('\nSpeedup: %.3fx' % (sides[1].rate / sides[0].rate))
    if a.check:
        print('Problems solved: full model %d of 8, accelerated %d of 8 (we measured 8 and 8, and 1.36x, on A100 GPUs)' % tuple(s.done['correct_all'] for s in sides))
        print('CHECK PASSED: both engines answered.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--session', type=Path, default=PROJECT / 'results/demo/session'); p.add_argument('--cap', type=int, default=8192)
    p.add_argument('--follow', help='print the progress of turn ID as plain text and exit'); p.add_argument('--stop', action='store_true', help='shut both engines down and exit'); p.add_argument('--check', action='store_true', help='run the default /math turn without the full-screen view, print both results and exit')
    p.add_argument('--interval', type=float, default=2.)
    p.add_argument('--tail', type=int, default=600); a = p.parse_args(); a.session = a.session.resolve()
    if a.stop: send(a.session, dict(id='stop', mode='quit')); print('asked both engines to stop'); return
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from tokenizers import Tokenizer     # the small tokenizer library alone: importing transformers takes minutes on a login node
    snapshots = sorted((PROJECT / 'hf_cache/hub/models--Qwen--Qwen3-8B/snapshots').iterdir())
    tokenizer = Tokenizer.from_file(str(snapshots[-1] / 'tokenizer.json'))
    sides = [Side(a.session, name, title, tokenizer) for name, title in SIDES]
    if a.follow or a.check: plain(a, sides, tokenizer)
    else: locale.setlocale(locale.LC_ALL, ''); curses.wrapper(interactive, a, sides, tokenizer)


if __name__ == '__main__': main()
