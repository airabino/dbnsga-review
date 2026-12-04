'''
Visual progress tracker for the Python and Rust optimizers.

Either backend appends one JSON line per generation to a progress file. A
background thread reads the file and draws the display, so it does not matter
which backend is running. The format is documented in rust_src_new/progress.rs,
which writes the same lines as ProgressWriter here.

- Python: Network.optimize(..., notebook=False, progress_path=None)
- Rust:   rust_bridge.optimize(rust_net, population, ..., notebook=False,
                               progress_path=None)

A progress file that is kept (progress_path) can also be watched, while the run
is going or afterwards, from another terminal:

    python -m src_new.progress run.jsonl

This file belongs at src_new/progress.py.
'''

import os
import sys
import json
import time
import tempfile
import threading
import warnings

from contextlib import contextmanager
from html import escape

import plotext

from rich.console import Console
from rich.console import Group
from rich.live import Live
from rich.text import Text
from tqdm import tqdm

# Seconds between display updates
REFRESH_INTERVAL = 0.5

# Seconds between status lines when the output is not a terminal
PLAIN_INTERVAL = 30.

# Hypervolume is -sys.maxsize when it is undefined, such values are not plotted
UNDEFINED = -9e18

# Most points drawn in a plot
MAX_POINTS = 500

# Seconds without a new line before checking if the process is still running
STALE_AFTER = 5.

# ------------------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------------------

def _number(value):
    '''
    JSON has no infinities or NaN, these become null
    '''
    value = float(value)

    return value if abs(value) < float('inf') else None

class ProgressWriter():
    '''
    Writes the progress file for the Python backend
    '''
    def __init__(self, path):

        self.file = open(path, 'w', encoding='utf-8')

    def start(self, max_iter, min_iter, retries, single_objective):

        self.write({
            'type': 'start',
            'backend': 'python',
            'pid': os.getpid(),
            'time': time.time(),
            'max_iter': int(max_iter),
            'min_iter': int(min_iter),
            'retries': int(retries),
            'measure': 'mean_fitness' if single_objective else 'hypervolume',
        })

    def iteration(self, iteration, hypervolume, best, retries_used):

        self.write({
            'type': 'iter',
            'iter': int(iteration),
            'time': time.time(),
            'hypervolume': _number(hypervolume),
            'best': _number(best),
            'retries_used': int(retries_used),
        })

    def end(self, reason):

        self.write({'type': 'end', 'time': time.time(), 'reason': reason})

    def write(self, line):

        if self.file is None:

            return

        try:

            self.file.write(json.dumps(line) + '\n')
            self.file.flush()

        except OSError as e:

            # Progress is not worth ending a run for
            warnings.warn(f'Progress file could not be written ({e})')
            self.file = None

    def close(self):

        if self.file is not None:

            self.file.close()
            self.file = None

# ------------------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------------------

class ProgressState():
    '''
    State of a run as read from its progress file
    '''
    def __init__(self, path):

        self.path = path
        self.offset = 0
        self.partial = b''
        self.reset()

    def reset(self):

        self.backend = ''
        self.pid = None
        self.max_iter = 0
        self.min_iter = 0
        self.retries = 0
        self.measure = 'hypervolume'

        self.iterations = []
        self.values = []
        self.iteration = 0
        self.value = None
        self.best = None
        self.retries_used = 0

        self.time_start = None
        self.time_first = None
        self.time_last = None
        self.reason = None

    def poll(self):
        '''
        Read whatever has been added to the file. An unfinished last line is
        kept for the next time.
        '''
        try:

            # The file was replaced by a new run
            if os.path.getsize(self.path) < self.offset:

                self.offset = 0
                self.partial = b''
                self.reset()

            with open(self.path, 'rb') as file:

                file.seek(self.offset)
                new = file.read()

        except OSError:

            return

        self.offset += len(new)
        lines = (self.partial + new).split(b'\n')
        self.partial = lines.pop()

        for line in lines:

            try:

                self.feed(json.loads(line))

            except (ValueError, KeyError, TypeError, AttributeError):

                continue

    def feed(self, line):

        kind = line['type']

        if kind == 'start':

            self.reset()
            self.backend = line['backend']
            self.pid = line['pid']
            self.max_iter = line['max_iter']
            self.min_iter = line['min_iter']
            self.retries = line['retries']
            self.measure = line['measure']
            self.time_start = line['time']

        elif kind == 'iter':

            self.iteration = line['iter']
            self.retries_used = line['retries_used']
            self.value = self.defined(line['hypervolume'])
            self.best = self.defined(line['best'])
            self.time_last = line['time']

            if self.time_first is None:

                self.time_first = line['time']

            if self.value is not None:

                self.iterations.append(self.iteration)
                self.values.append(self.value)

        elif kind == 'end':

            self.time_last = line['time']
            self.reason = line['reason']

    @staticmethod
    def defined(value):

        return None if value is None or value <= UNDEFINED else value

    @property
    def name(self):

        return 'Mean Fitness' if self.measure == 'mean_fitness' else 'Hypervolume'

    def display_value(self, value):
        '''
        Mean fitness is stored negated
        '''
        if value is None:

            return 'n/a'

        return f'{-value if self.measure == "mean_fitness" else value:.6g}'

    def elapsed(self):

        if self.time_start is None:

            return 0.

        start = self.time_first or self.time_start
        stop = time.time() if self.reason is None else self.time_last or start

        return max(stop - start, 0.)

    def rate(self):
        '''
        Iterations per second over completed iterations
        '''
        if self.iteration == 0 or self.time_last <= self.time_first:

            return None

        return self.iteration / (self.time_last - self.time_first)

    def meter(self, width):
        '''
        The standard tqdm line. The remaining time is to max_iter, so it is an
        upper limit if the run stops early.
        '''
        return tqdm.format_meter(
            self.iteration, self.max_iter, self.elapsed(), ncols=width, rate=self.rate(),
            )

    def meter_parts(self):
        '''
        The text of the standard tqdm line before and after the bar, and the
        completed percentage, for a display that draws the bar itself
        '''
        before, after = tqdm.format_meter(
            self.iteration, self.max_iter, self.elapsed(), rate=self.rate(),
            bar_format='{l_bar}\n{r_bar}',
            ).split('\n')

        percent = 100. * self.iteration / self.max_iter if self.max_iter else 0.

        return before, after, min(percent, 100.)

    def status(self):

        if self.time_start is None:

            return 'Waiting for the run to start'

        if self.reason is not None:

            return {
                'converged': 'Finished: converged',
                'max_iter': 'Finished: reached max_iter',
            }.get(self.reason, 'Stopped')

        if self.time_first is None:

            return 'Evaluating the initial population'

        return 'Running'

    def details(self):

        if self.time_first is None:

            return self.status()

        parts = [
            f'{self.status()} ({self.backend})',
            f'{self.name} {self.display_value(self.value)}',
        ]

        # Early termination is not assessed, nor the best value updated, before
        # min_iter
        if self.iteration > self.min_iter:

            parts.append(f'Best {self.display_value(self.best)}')
            parts.append(f'Retries {self.retries_used}/{self.retries}')

        else:

            parts.append(f'Retries counted after iteration {self.min_iter}')

        return ' | '.join(parts)

    def series(self):
        '''
        Values to plot and their label. Hypervolume is in multiplied objective
        units so it is shown relative to its initial value if there is one.
        '''
        step = max(len(self.values) // MAX_POINTS, 1)
        x = self.iterations[::step]
        y = self.values[::step]

        # Always including the latest value
        if x and x[-1] != self.iterations[-1]:

            x = x + [self.iterations[-1]]
            y = y + [self.values[-1]]

        if self.measure == 'mean_fitness':

            return x, [-v for v in y], self.name

        if y and self.iterations[0] == 0 and y[0] > 0:

            return x, [v / y[0] for v in y], f'{self.name} / Initial {self.name}'

        return x, y, self.name

    def is_stale(self):
        '''
        True if the run has gone quiet and its process no longer exists on this
        machine
        '''
        # On Windows os.kill would end the process instead of checking for it
        if os.name == 'nt' or self.pid is None or self.reason is not None:

            return False

        if time.time() - (self.time_last or self.time_start) < STALE_AFTER:

            return False

        try:

            os.kill(self.pid, 0)

        except ProcessLookupError:

            return True

        except OSError:

            return False

        return False

# ------------------------------------------------------------------------------
# Displays
# ------------------------------------------------------------------------------

class TerminalDisplay():
    '''
    Progress bar and text plot redrawn in place
    '''
    def __init__(self):

        self.console = Console(file=sys.stdout)
        self.plot_failed = False
        self.live = Live(
            console=self.console, auto_refresh=False, vertical_overflow='crop',
            )

    def start(self):

        self.live.start()

    def update(self, state):

        self.live.update(self.render(state), refresh=True)

    def stop(self, state):

        self.update(state)
        self.live.stop()

    def render(self, state):

        width = self.console.width
        parts = [
            Text(state.meter(width - 1), style='bold green', no_wrap=True),
            Text(state.details()),
        ]

        # Leaving room for the lines above
        height = min(18, self.console.height - 6)
        x, y, label = state.series()

        if len(x) > 1 and height >= 6 and not self.plot_failed:

            # A plot that fails is dropped, the bar and status stay
            try:

                parts.append(
                    Text.from_ansi(self.plot(x, y, label, state, width - 1, height))
                    )

            except Exception as e:

                self.plot_failed = True
                warnings.warn(f'Progress plot stopped ({type(e).__name__}: {e})')

        return Group(*parts)

    def plot(self, x, y, label, state, width, height):

        # plotext 6 replaced the plotext 5 functions
        if not hasattr(plotext, 'clear_figure'):

            return self.plot6(x, y, label, state, width, height)

        plotext.clear_figure()
        plotext.theme('clear')
        plotext.plot_size(min(width, 110), height)
        plotext.plot(x, y, marker='braille', color='green')

        if 0 < state.min_iter < x[-1]:

            plotext.vline(state.min_iter, 'gray')

        plotext.title(label)
        plotext.xlabel('Iteration')

        return plotext.build()

    def plot6(self, x, y, label, state, width, height):

        figure = plotext.figure
        figure.clear()
        figure.theme('simple')
        figure.plot_size(min(width, 110), height)

        # Drawn first so that the values are on top of it
        if 0 < state.min_iter < x[-1]:

            marker = plotext.marker('braille', pixel='gray')
            line = figure.signal([state.min_iter] * 2, [min(y), max(y)], marker=marker)
            line.lines()
            figure.draw(line)

        values = figure.signal(x, y, marker=plotext.marker('braille', pixel='green'))
        values.lines()
        figure.draw(values)

        figure.title(label)
        figure.label('Iteration', axis='x')

        return figure.build().string()

class NotebookDisplay():
    '''
    Progress bar and SVG plot updated in place in the cell output
    '''
    def start(self):

        from IPython.display import HTML, display

        self.html = HTML
        self.handle = display(HTML(''), display_id=True)

    def update(self, state):

        self.handle.update(self.html(self.render(state)))

    def stop(self, state):

        self.update(state)

    def render(self, state):

        return (
            '<div style="font-family:monospace;max-width:720px">'
            f'{self.meter(state)}'
            f'<div>{escape(state.details())}</div>'
            f'{self.plot(state)}</div>'
            )

    def meter(self, state):
        '''
        The bar takes whatever width the text leaves, so that the line is always
        as wide as the plot. If there is not enough room on one line then the
        text after the bar moves to the next.
        '''
        before, after, percent = state.meter_parts()

        return (
            '<div style="display:flex;flex-wrap:wrap;align-items:center;white-space:pre">'
            f'<span>{escape(before)}</span>'
            '<div style="flex:1 1 60px;height:1em">'
            f'<div style="width:{percent:.2f}%;height:100%;background:#1f9d3a"></div></div>'
            f'<span>{escape(after)}</span></div>'
            )

    def plot(self, state):

        x, y, label = state.series()

        if len(x) < 2:

            return ''

        # Plot area within the 720 x 300 image
        left, right, top, bottom = 80, 705, 30, 255
        x_max = x[-1]
        y_min, y_max = min(y), max(y)

        if y_min == y_max:

            pad = abs(y_min) * 0.05 or 1.
            y_min, y_max = y_min - pad, y_max + pad

        def px(v):

            return left + (right - left) * v / x_max

        def py(v):

            return bottom - (bottom - top) * (v - y_min) / (y_max - y_min)

        parts = []

        for k in range(5):

            value = y_min + (y_max - y_min) * k / 4
            parts.append(
                f'<line x1="{left}" x2="{right}" y1="{py(value):.1f}" '
                f'y2="{py(value):.1f}" stroke="currentColor" stroke-opacity="0.15"/>'
                f'<text x="{left - 6}" y="{py(value) + 4:.1f}" '
                f'text-anchor="end">{value:.4g}</text>'
                )

        for value in sorted({round(x_max * k / 5) for k in range(6)}):

            parts.append(
                f'<text x="{px(value):.1f}" y="{bottom + 17}" '
                f'text-anchor="middle">{value}</text>'
                )

        if 0 < state.min_iter < x_max:

            at = px(state.min_iter)
            parts.append(
                f'<line x1="{at:.1f}" x2="{at:.1f}" y1="{top}" y2="{bottom}" '
                'stroke="currentColor" stroke-opacity="0.5" stroke-dasharray="4"/>'
                f'<text x="{at + 4:.1f}" y="{bottom - 5}">min_iter</text>'
                )

        points = ' '.join(f'{px(a):.1f},{py(b):.1f}' for a, b in zip(x, y))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="#1f9d3a" stroke-width="2"/>'
            )

        middle = (left + right) / 2

        return (
            '<svg viewBox="0 0 720 300" width="100%" style="color:inherit" '
            'font-size="12" fill="currentColor" xmlns="http://www.w3.org/2000/svg">'
            f'<text x="{middle}" y="18" text-anchor="middle">{escape(label)}</text>'
            f'{"".join(parts)}'
            f'<text x="{middle}" y="292" text-anchor="middle">Iteration</text></svg>'
            )

class BarDisplay():
    '''
    tqdm bar with the current value, for a notebook without notebook=True where
    a redrawn text plot displays badly
    '''
    def start(self):

        self.bar = None

    def update(self, state):

        if self.bar is None:

            if state.time_first is None:

                return

            self.bar = tqdm(
                total=state.max_iter, file=sys.stdout, ncols=110, colour='green',
                mininterval=0, smoothing=0,
                )

            # The run started before the bar was drawn
            self.bar.start_t -= state.elapsed()

        self.bar.n = state.iteration
        self.bar.set_postfix_str(
            f'{state.name} {state.display_value(state.value)}', refresh=True
            )

    def stop(self, state):

        self.update(state)

        if self.bar is not None:

            self.bar.close()

        print(state.details())

class PlainDisplay():
    '''
    Occasional status lines, for output redirected to a file
    '''
    def start(self):

        self.printed = 0.

    def update(self, state, force=False):

        now = time.time()

        if force or now - self.printed >= PLAIN_INTERVAL:

            self.printed = now
            print(f'{state.meter(80)} {state.details()}', flush=True)

    def stop(self, state):

        self.update(state, force=True)

def _in_notebook():

    if 'IPython' not in sys.modules:

        return False

    shell = sys.modules['IPython'].get_ipython()

    return shell is not None and hasattr(shell, 'kernel')

def make_display(notebook=False):

    if notebook:

        return NotebookDisplay()

    if _in_notebook():

        return BarDisplay()

    if sys.stdout.isatty():

        return TerminalDisplay()

    return PlainDisplay()

class ProgressMonitor():
    '''
    Draws the display for a progress file from a background thread. Display
    errors end the display but never the run.
    '''
    def __init__(self, path, notebook=False):

        self.state = ProgressState(path)
        self.display = make_display(notebook)
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.failed = False

    def attempt(self, function, *args):

        if self.failed:

            return

        try:

            function(*args)

        except Exception as e:

            self.failed = True
            warnings.warn(f'Progress display stopped ({type(e).__name__}: {e})')

    def start(self):

        self.attempt(self.display.start)
        self.thread.start()

    def run(self):

        while not self.finished.wait(REFRESH_INTERVAL):

            self.state.poll()
            self.attempt(self.display.update, self.state)

    def stop(self):

        self.finished.set()
        self.thread.join()
        self.state.poll()

        # The run ended without saying so
        if self.state.reason is None:

            self.state.reason = 'stopped'
            self.state.time_last = self.state.time_last or self.state.time_start

        displaying = not self.failed
        self.attempt(self.display.stop, self.state)

        # A terminal display that failed must still give the terminal back
        if isinstance(self.display, TerminalDisplay) and (self.failed or not displaying):

            self.display.live.stop()

# ------------------------------------------------------------------------------
# Use by the backends
# ------------------------------------------------------------------------------

@contextmanager
def progress_session(path=None, notebook=False, disable=False):
    '''
    Show the display while the body runs. Yields the path of the progress file
    that the backend should write, or None if there is nothing to write. With
    no path given a temporary file is used and deleted afterwards. An existing
    file at path is replaced.
    '''
    if disable:

        yield path
        return

    temporary = path is None

    if temporary:

        handle, path = tempfile.mkstemp(prefix='optimize_', suffix='.jsonl')
        os.close(handle)

    else:

        # Removing a previous run before the display starts reading
        open(path, 'w').close()

    monitor = ProgressMonitor(path, notebook=notebook)
    monitor.start()

    try:

        yield path

    finally:

        monitor.stop()

        if temporary:

            try:

                os.remove(path)

            except OSError:

                pass

class ProgressTracker():
    '''
    Progress for the Python backend's optimization loop:

        tracker = ProgressTracker(...)

        for idx in tracker.track(range(max_iter), initial_hypervolume):

            ...
            tracker.update(idx + 1, hypervolume, best_hypervolume, retries_used)

            if converged:

                tracker.converged = True
                break
    '''
    def __init__(self, max_iter, min_iter=0, retries=0, single_objective=False,
                 path=None, notebook=False, disable=False):

        self.parameters = (max_iter, min_iter, retries, single_objective)
        self.session = {'path': path, 'notebook': notebook, 'disable': disable}
        self.writer = None
        self.converged = False

    def track(self, iterable, initial):

        with progress_session(**self.session) as path:

            if path is not None:

                self.writer = ProgressWriter(path)
                self.writer.start(*self.parameters)
                self.writer.iteration(0, initial, initial, 0)

            reason = 'stopped'

            try:

                yield from iterable

                reason = 'max_iter'

            finally:

                # Leaving the loop early closes this generator
                if self.converged:

                    reason = 'converged'

                if self.writer is not None:

                    self.writer.end(reason)
                    self.writer.close()

    def update(self, iteration, hypervolume, best, retries_used):

        if self.writer is not None:

            self.writer.iteration(iteration, hypervolume, best, retries_used)

# ------------------------------------------------------------------------------
# Watching a progress file from another terminal
# ------------------------------------------------------------------------------

def watch(path):

    state = ProgressState(path)
    display = make_display()
    display.start()

    try:

        while True:

            state.poll()

            if state.is_stale():

                state.reason = 'stopped'

            if state.reason is not None:

                break

            display.update(state)
            time.sleep(REFRESH_INTERVAL)

    except KeyboardInterrupt:

        pass

    finally:

        display.stop(state)

if __name__ == '__main__':

    if len(sys.argv) != 2:

        sys.exit('Usage: python -m src_new.progress <progress file>')

    watch(sys.argv[1])
