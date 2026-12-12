"""Check the network viewer and offline branch experiment in sandboxed Chromium."""

import functools
import hashlib
import http.server
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ['model_1d', 'model_2d', 'model_complex']
VIEWS = ['network', 'splines', 'inference', 'training']
EXPLANATIONS = {
    'network': 'sampled edge RMS',
    'splines': 'base activation plus Gaussian RBF',
    'inference': 'actual activations',
    'training': 'recorded training loss',
}


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def route_local_libraries(page, origin, directory):
    libraries = {
        'https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js': 'd3.min.js',
        'https://cdn.plot.ly/plotly-2.35.2.min.js': 'plotly.min.js',
    }

    def serve(route):
        url = route.request.url
        if url.startswith(origin + '/'):
            route.continue_()
        elif url in libraries:
            route.fulfill(path=pathlib.Path(directory) / libraries[url], content_type='text/javascript',
                          headers={'Access-Control-Allow-Origin': '*'})
        else:
            route.abort()

    page.route('**/*', serve)


def check_initial_load(page, url):
    held = []
    datasets = url + 'data/datasets.json'
    page.route(datasets, lambda route: held.append(route), times=1)
    with page.expect_request(datasets):
        page.goto(url, wait_until='domcontentloaded')
    for key in ['Tab', 'Tab', 'ArrowDown']:
        page.keyboard.press(key)
    assert page.locator('#model-select').is_disabled()
    assert page.locator('#visualization-mode').is_disabled()
    assert page.locator('#play-button').is_disabled()
    assert page.locator('#main-content').is_hidden()
    assert not page.evaluate('!!document.activeElement.closest("nav, main")')
    held.pop().continue_()
    page.wait_for_selector('#main-content')
    assert page.locator('#visualization-mode').input_value() == 'network'


def check_model_order(page, url):
    gaussian = url + 'data/model_2d.json'
    picker = page.locator('#model-select')
    main = page.locator('#main-content')
    page.select_option('#visualization-mode', 'network')

    def delay_gaussian():
        held = []
        page.route(gaussian, lambda route: held.append(route), times=1)
        # Observe the actual load promise so we wait for JSON parsing and the
        # controller's success/error handler, not a guessed network delay.
        page.evaluate('''() => {
            const load = kanApp.loadModel;
            kanApp.loadModel = name => {
                delete kanApp.loadModel;
                window.lateLoad = load.call(kanApp, name);
                return window.lateLoad;
            };
        }''')
        with page.expect_request(gaussian):
            picker.select_option('model_2d')
        assert picker.is_enabled() and main.is_hidden()
        assert page.locator('#visualization-mode').is_disabled()
        assert page.locator('#play-button').is_disabled()
        return held.pop()

    def select(name):
        picker.select_option(name)
        main.wait_for()

    # A → B, then A → B → A with both possible completions of the old A.
    late = delay_gaussian()
    select('model_1d')
    late.continue_()
    page.evaluate('window.lateLoad')
    assert picker.input_value() == 'model_1d'
    assert page.evaluate('kanApp.currentModel.metadata.target_id') == '1d_sine_wave'

    for invalid in (False, True):
        late = delay_gaussian()
        select('model_complex')
        select('model_2d')
        edge = page.get_by_label('Inspect edge', exact=True)
        edge.select_option(label='layer 2, input 6 → output 0')
        page.locator('#probe-edge').press('Enter')
        assert page.locator('#probe-x:focus').count() == 1
        assert page.locator('#connection-select').input_value() == '6-0'
        page.select_option('#connection-select', '7-0')
        page.locator('#probe-x').press('End')
        page.select_option('#visualization-mode', 'network')
        assert edge.locator('option:checked').inner_text() == 'layer 2, input 7 → output 0'
        endpoint = page.evaluate('document.querySelector("#edge-spline-plot").data[0].y.at(-1)')
        page.locator('#probe-edge').press('Enter')
        if invalid:
            late.fulfill(content_type='application/json', body='{')
        else:
            late.continue_()
        page.evaluate('window.lateLoad')
        assert main.is_visible() and page.locator('#loading-overlay').is_hidden()
        assert page.locator('#probe-x:focus').count() == 1
        assert page.locator('#layer-select').input_value() == '1'
        assert page.locator('#connection-select').input_value() == '7-0'
        assert page.locator('#probe-x').input_value() == '2'
        assert abs(float(page.locator('#probe-total').inner_text()) - endpoint) < 0.000006
        page.select_option('#visualization-mode', 'network')
        select('model_1d')

    # A failure of the current selection must still be visible and recoverable.
    page.route(gaussian, lambda route: route.fulfill(content_type='application/json', body='{'), times=1)
    picker.select_option('model_2d')
    page.wait_for_selector('#loading-overlay button')
    assert main.is_hidden() and 'model_2d' in page.locator('#loading-overlay').inner_text()
    select('model_1d')


# Connection, trace, point, displayed input and signed total. On 0→4 the sample
# only 0.005 from the first center has the opposite sign.
PROBE_POINTS = {
    'model_1d': [('0-2', 3, 0, '-1.00', '+0.00198'),
                 ('0-4', 3, 0, '-1.00', '-0.00453'),
                 ('0-4', 0, 50, '-0.994974911', '+0.00289')],
    'model_2d': [('1-5', 0, 58, '-0.834170878', '-0.00330')],
    'model_complex': [('0-5', 3, 0, '-1.00', '+0.00537')],
}


def probe_position(plot, curve, index):
    return plot.evaluate('''(plot, [curve, index]) => {
        const {x, y} = plot.data[curve];
        if (curve === 3) {
            const diamond = plot.querySelectorAll('.xy2 .point')[index].getBoundingClientRect();
            return [x[index], diamond.left + diamond.width / 2, diamond.top + diamond.height / 2];
        }
        const {xaxis, yaxis} = plot._fullLayout;
        const rect = plot.querySelector('.xy .nsewdrag').getBoundingClientRect();
        return [x[index], rect.left + xaxis.l2p(x[index]), rect.top + yaxis.l2p(y[index])];
    }''', [curve, index])


def check_probe_selection(page, x, label, expected_total):
    # The native thumb serializes to about 15 significant digits. The plot must be exact.
    assert abs(float(page.locator('#probe-x').input_value()) - x) < 1e-14
    assert page.locator('#probe-input').inner_text() == label
    assert page.locator('#probe-total').inner_text() == expected_total
    assert page.locator('#spline-plot').evaluate('''(plot, x) => {
        const cursor = plot.layout.shapes[0];
        return cursor.x0 === x && cursor.x1 === x && plot.data[4].x.every(value => value === x);
    }''', x)


def check_probe_point(page, connection, curve, index, label, expected_total, *, touch=False):
    page.select_option('#layer-select', '0')
    page.select_option('#connection-select', connection)
    plot = page.locator('#spline-plot')
    plot.scroll_into_view_if_needed()
    x, left, top = probe_position(plot, curve, index)
    assert abs(x - float(label)) < 5e-10
    if touch:
        page.touchscreen.tap(left, top)
    else:
        page.mouse.move(left, top)
    tooltip = plot.locator('.hoverlayer .hovertext')
    tooltip.wait_for()
    preview = tooltip.text_content()
    title = 'Center' if curve == 3 else 'Edge input'
    assert f'{title}: {label}' in preview and f'Full edge: {expected_total}' in preview, preview

    if curve == 3:
        assert tooltip.evaluate('''tip => {
            const box = tip.querySelector('path').getBoundingClientRect();
            const text = tip.querySelector('text.nums').getBoundingClientRect();
            const row = document.querySelector('#spline-plot .xy2 .point').getBoundingClientRect();
            return box.top <= text.top && text.bottom <= box.bottom && box.bottom < row.top;
        }''')
    if not touch:
        page.mouse.click(left, top)
    check_probe_selection(page, x, label, expected_total)
    for field, name in [('base', 'Scaled base'), ('rbf', 'Gaussian RBF')]:
        assert f'{name}: {page.locator("#probe-" + field).inner_text()}' in preview, preview
    if touch:
        return
    page.mouse.move(0, 0)
    slider = page.locator('#probe-x')
    slider.press('Home')
    slider.press('ArrowRight')
    assert slider.input_value() == '-1.99'
    page.mouse.click(left, top)
    check_probe_selection(page, x, label, expected_total)
    page.select_option('#visualization-mode', 'network')
    page.locator('#probe-edge').press('Enter')
    check_probe_selection(page, x, label, expected_total)


def check_center_press(page, *, touch=False):
    page.select_option('#layer-select', '0')
    page.select_option('#connection-select', '0-4')
    plot = page.locator('#spline-plot')
    plot.scroll_into_view_if_needed()
    sample, sx, sy = probe_position(plot, 0, 50)
    center, cx, cy = probe_position(plot, 3, 0)
    plot.evaluate('''plot => {
        plot.selections = [];
        plot.on('plotly_update', () => plot.selections.push(plot.layout.shapes[0].x0));
    }''')

    if touch:
        # A quick return to the curve must not reuse the previous tap's center.
        page.touchscreen.tap(cx - 3, cy)
        page.touchscreen.tap(sx, sy)
        check_probe_selection(page, sample, '-0.994974911', '+0.00289')
        assert plot.evaluate('plot => plot.selections') == [center, sample]
        return

    # Same plot, opposite signs. Press before Plotly can settle on a hover target.
    page.mouse.click(cx, cy)
    check_probe_selection(page, center, '-1.00', '-0.00453')
    assert plot.evaluate('plot => plot.selections.splice(0)') == [center]
    for delay in (12, 15, 20, 95):
        page.mouse.move(sx - 3, sy)
        page.mouse.move(sx, sy, steps=7)
        page.wait_for_timeout(delay)
        page.mouse.down()
        page.wait_for_timeout(65)
        page.mouse.up()
        check_probe_selection(page, sample, '-0.994974911', '+0.00289')
        page.mouse.move(cx - 3, cy)
        page.mouse.move(cx, cy)
        page.wait_for_timeout(delay)
        page.mouse.down()
        page.wait_for_timeout(65)
        page.mouse.up()
        check_probe_selection(page, center, '-1.00', '-0.00453')
        assert plot.evaluate('plot => plot.selections.splice(0)') == [sample, center]

    # Neither a corner of the bounding box nor a drag back onto the marker is a click.
    page.mouse.click(sx, sy)
    page.mouse.click(cx + 4, cy + 4)
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + 12, cy)
    page.mouse.move(cx, cy)
    page.mouse.up()
    check_probe_selection(page, sample, '-0.994974911', '+0.00289')
    assert plot.evaluate('plot => plot.selections') == [sample]


def check_rms_width(page):
    edges = page.locator('#network-svg .edge')
    weights = edges.evaluate_all('lines => lines.map(line => line.__data__.weight)')
    weakest = weights.index(min(weights))
    strongest = weights.index(max(weights))

    def width(index):
        return edges.nth(index).evaluate('line => parseFloat(getComputedStyle(line).strokeWidth)')

    page.select_option('#network-edge-select', str(strongest))
    before = width(weakest)
    page.select_option('#network-edge-select', str(weakest))
    assert width(weakest) == before < width(strongest)


def check_network_rotation(page):
    node = page.get_by_label('Inspect node', exact=True)
    edge = page.get_by_label('Inspect edge', exact=True)
    [node_id] = node.select_option(label='hidden, layer 1, node 6')
    [edge_id] = edge.select_option(label='layer 2, input 6 → output 4')
    for width, height in [(844, 390), (390, 844)]:
        page.set_viewport_size({'width': width, 'height': height})
        # Measure rendered coordinates: a stale viewBox can halve the drawing on rotation.
        page.wait_for_function('''() => {
            const svg = document.querySelector('#network-svg');
            const boxes = [...svg.querySelectorAll('.node-label')].map(n => n.getBoundingClientRect());
            const span = axis => Math.max(...boxes.map(b => b[axis])) - Math.min(...boxes.map(b => b[axis]));
            return span('y') > 0.8 * svg.clientHeight && span('x') > 0.75 * svg.clientWidth;
        }''', timeout=3000)
        assert node.input_value() == node_id and edge.input_value() == edge_id
        for kind, selected in [('node', node_id), ('edge', edge_id)]:
            mark = page.locator(f'#network-svg .{kind}.selected')
            assert mark.evaluate('el => String(el.__data__.id)') == selected
    page.set_viewport_size({'width': 1440, 'height': 1100})


def check_inference_graph(page):
    page.locator('#inference-svg').evaluate('''svg => {
        const { activations, edges } = kanApp.inferenceEngine.evaluation;
        const nodes = [...svg.querySelectorAll('.inference-node')];
        const lines = [...svg.querySelectorAll('.inference-edge')];
        const labels = [...svg.querySelectorAll('.activation-text')];
        const [blue, red] = [...document.querySelectorAll('#inference-legend strong')]
            .map(mark => getComputedStyle(mark).color);
        const rgb = color => color.slice(4, -1).split(',').map(Number);
        if (!(rgb(blue)[2] > rgb(blue)[0] && rgb(red)[0] > rgb(red)[2]))
            throw Error('Wrong sign colors in legend');
        const color = value => value < 0 ? red : blue;
        const values = activations.flat();
        if (nodes.length !== values.length || labels.length !== values.length ||
            lines.length !== edges.flat(2).length) throw Error('Incomplete inference diagram');
        nodes.forEach((node, i) => {
            if (getComputedStyle(node).fill !== color(values[i]))
                throw Error(`Wrong sign for node ${i}: ${values[i]}`);
        });
        for (const line of lines) {
            const {layer, input, output} = line.__data__;
            if (getComputedStyle(line).stroke !== color(edges[layer][output][input]))
                throw Error(`Wrong sign for edge ${layer}:${input}→${output}`);
        }
        const frame = svg.getBoundingClientRect();
        const boxes = [...labels, ...nodes].map(mark => mark.getBoundingClientRect());
        boxes.forEach((a, i) => {
            if (!a.width || !a.height || a.left < frame.left || a.right > frame.right ||
                a.top < frame.top || a.bottom > frame.bottom) throw Error(`Clipped mark ${i}`);
            for (let j = 0; j < i; j++) {
                const b = boxes[j];
                if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom)
                    throw Error(`Overlapping marks ${i} and ${j}`);
            }
        });
    }''')


def check_cancellation(browser, preview):
    subprocess.run(['node', '--test', 'tests/cancellation.cjs'], cwd=ROOT, check=True, stdout=sys.stderr)
    portable = pathlib.Path(preview) / 'cancellation.html'
    with portable.open('wb') as output:
        subprocess.run(['node', 'docs/cancellation/experiment.cjs', '--html'], cwd=ROOT,
                       check=True, stdout=output)
    page = browser.new_page()
    errors, requests = [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda request: requests.append(request.url))
    page.route('**/*', lambda route: route.continue_() if route.request.url.startswith('file:') else route.abort())
    page.goto(portable.as_uri())
    page.wait_for_selector('#experiment')
    assert all(url == portable.as_uri() for url in requests), requests
    assert page.locator('#checkpoint-warning').is_hidden()
    split = page.locator('#split')

    def preset(name):
        page.get_by_role('button', name=name, exact=True).click()

    def patch():
        return page.locator('#branches [aria-pressed=true]').all_text_contents()

    preset('Joint 7')
    chosen = patch()
    assert chosen == ['02', '04', '05', '07', '08', '11', '13']
    assert 'Subset meets both limits' in page.locator('#verdict').inner_text()
    assert 'Reference model passed' in page.locator('#verdict').inner_text()
    split.select_option('test')
    assert patch() == chosen
    assert page.locator('#error').inner_text() == '23.93%'
    assert page.locator('#leakage').inner_text() == '10.04%'
    assert 'Miss' in page.locator('#leakage-goal').inner_text()
    page.locator('#sample').press('End')
    assert 'Dot 512 of 512' in page.locator('#sample').get_attribute('aria-valuetext')

    # Both of these misses look like ties to two decimal places.
    preset('None')
    for branch in (1, 5, 6, 8, 10, 11, 12, 13, 14):
        preset(f'{branch:02d}')
    assert page.locator('#leakage').inner_text() == '8.75938%'
    assert 'Miss · limit 8.75810%' in page.locator('#leakage-goal').inner_text()
    split.select_option('discovery')
    preset('All')
    for branch in ('00', '06', '07'):
        preset(branch)
    assert page.locator('#error').inner_text() == '25.00373%'
    assert 'Miss · limit 25.00000%' in page.locator('#error-goal').inner_text()

    page.goto((ROOT / 'docs/cancellation/viewer.html').as_uri())
    picker = page.locator('#model')
    picker.set_input_files(ROOT / 'web/data/model_1d.json')
    page.wait_for_selector('#problem:not(:empty)')
    model = json.loads((ROOT / 'web/data/model_2d.json').read_bytes())
    for scale in ('scale_base', 'scale_rbf'):
        model['layers'][1][scale] *= 0.5
    modified = json.dumps(model).encode()
    picker.set_input_files({'name': 'model_2d.json', 'mimeType': 'application/json', 'buffer': modified})
    preset('Joint 7')
    warning = page.locator('#checkpoint-warning')
    assert warning.is_visible() and hashlib.sha256(modified).hexdigest()[:12] in warning.inner_text()
    verdict = page.locator('#verdict')
    assert 'Subset meets both limits' in verdict.inner_text()
    assert 'Reference model failed' in verdict.inner_text()
    assert '96.50%' in verdict.inner_text() and '20.00%' in verdict.inner_text()
    assert verdict.evaluate('el => getComputedStyle(el).color === getComputedStyle(document.querySelector("#checkpoint-warning")).color')
    page.set_viewport_size({'width': 320, 'height': 900})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors, errors
    page.close()


def keyboard_choice(locator):
    locator.focus()
    locator.press('Home')
    locator.press('ArrowDown')
    locator.press('Enter')
    locator.press('Escape')


def layout_observation(page, model, view, width):
    observation = page.evaluate('''() => {
        const panel = document.querySelector('.panel.active');
        const chart = panel.querySelector('.visualization-container > *');
        const focused = document.activeElement;
        const style = getComputedStyle(focused);
        return {
            viewport_width: innerWidth,
            document_width: document.documentElement.scrollWidth,
            body_width: document.body.scrollWidth,
            panel_width: panel.getBoundingClientRect().width,
            chart_width: chart.getBoundingClientRect().width,
            focus_outline: {style: style.outlineStyle, width: style.outlineWidth},
            focused_view: focused.dataset.view,
            explanation: document.querySelector('#view-explanation').textContent
        };
    }''')
    assert observation['viewport_width'] == width, observation
    assert observation['document_width'] <= width, observation
    assert observation['body_width'] <= width, observation
    assert 200 <= observation['chart_width'] <= width, observation
    assert observation['focus_outline']['style'] != 'none', observation
    assert float(observation['focus_outline']['width'].removesuffix('px')) >= 2, observation
    assert observation['focused_view'] == view, observation
    return {'model': model, 'view': view, **observation}


def numerical_observation(page, evaluation):
    tables = [
        ('Actual node activations',
         [f'{"Input" if layer == 0 else f"Layer {layer}"}, node {node}'
          for layer, values in enumerate(evaluation['activations']) for node in range(len(values))],
         [value for values in evaluation['activations'] for value in values]),
        ('Signed edge contributions',
         [f'Layer {layer + 1}, input {input_index}, output {output}'
          for layer, outputs in enumerate(evaluation['edges'])
          for output, inputs in enumerate(outputs) for input_index in range(len(inputs))],
         [value for outputs in evaluation['edges'] for inputs in outputs for value in inputs]),
    ]
    observations = {}
    for name, expected_labels, expected_values in tables:
        table = page.get_by_role('table', name=name, exact=True)
        assert table.count() == 1
        assert table.evaluate('(element) => element.closest(\'[role="img"]\') === null')
        labels = table.get_by_role('rowheader').all_text_contents()
        values = table.get_by_role('cell').all_text_contents()
        assert labels == expected_labels, labels
        assert len(values) == len(expected_values)
        assert all(abs(float(label) - value) <= 0.000000501
                   for label, value in zip(values, expected_values))
        snapshot = table.aria_snapshot()
        assert f'table "{name}"' in snapshot
        assert f'rowheader "{expected_labels[0]}"' in snapshot
        observations[name] = {'rows': len(values), 'first_label': labels[0],
                              'first_value': values[0], 'last_value': values[-1]}
    return observations


with tempfile.TemporaryDirectory(prefix='kan-pages-preview-') as preview:
    (pathlib.Path(preview) / 'kan-visualizer').symlink_to(ROOT / 'web', target_is_directory=True)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=preview))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f'http://127.0.0.1:{server.server_port}'
    url = f'{origin}/kan-visualizer/'
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, chromium_sandbox=True,
                                                 executable_path=os.environ.get('KAN_CHROMIUM_PATH'))
            check_cancellation(browser, preview)
            page = browser.new_page(viewport={'width': 1440, 'height': 1100}, device_scale_factor=1)
            touch = browser.new_page(viewport={'width': 390, 'height': 844}, is_mobile=True, has_touch=True)
            errors, failed_requests, bad_responses, local_paths = [], [], [], []
            for viewer in (page, touch):
                if libraries := os.environ.get('KAN_BROWSER_LIBS'):
                    route_local_libraries(viewer, origin, libraries)
                viewer.on('console', lambda message: errors.append(message.text) if message.type == 'error' else None)
                viewer.on('pageerror', lambda error: errors.append(str(error)))
                viewer.on('requestfailed', lambda request: failed_requests.append({'url': request.url, 'failure': request.failure}))
                viewer.on('response', lambda response: bad_responses.append({'url': response.url, 'status': response.status}) if response.status >= 400 else None)
                viewer.on('request', lambda request: local_paths.append(request.url.removeprefix(origin)) if request.url.startswith(origin) else None)
            touch.goto(url)
            touch.select_option('#visualization-mode', 'splines')
            check_center_press(touch, touch=True)
            for model, points in PROBE_POINTS.items():
                if touch.locator('#model-select').input_value() != model:
                    touch.select_option('#model-select', model)
                for point in points:
                    check_probe_point(touch, *point, touch=True)
            touch.close()
            check_initial_load(page, url)
            assert page.locator('.guide-steps button').count() == 4
            assert 'illustrate connectivity' in page.locator('#motion-note').inner_text()
            assert 'recompute predictions' in page.locator('#motion-note').inner_text()
            records, layouts, keyboard_records = [], [], []
            for width in [1440, 390, 320]:
                page.set_viewport_size({'width': width, 'height': 1100})
                for model in MODELS:
                    if page.locator('#model-select').input_value() != model:
                        page.select_option('#model-select', model)
                    page.wait_for_function('(name) => window.kanApp.currentModelName === name && window.kanApp.currentModel.metadata.target_id === ({model_1d: "1d_sine_wave", model_2d: "2d_gaussian", model_complex: "2d_complex"})[name]', arg=model)
                    for view in VIEWS:
                        guide_button = page.locator(f'.guide-steps button[data-view="{view}"]')
                        guide_button.focus()
                        guide_button.press('Enter')
                        page.wait_for_selector(f'#{view}-panel.active')
                        assert page.locator('#visualization-mode').input_value() == view
                        assert guide_button.get_attribute('aria-current') == 'step'
                        assert page.locator('.guide-steps button[aria-current]').count() == 1
                        assert EXPLANATIONS[view] in page.locator('#view-explanation').inner_text()
                        if view == 'network':
                            assert page.locator('#network-svg circle.node').count() > 0
                        elif view == 'splines':
                            page.wait_for_selector('#spline-plot .main-svg')
                        elif view == 'inference':
                            page.wait_for_selector('#activation-plot .main-svg')
                        else:
                            page.wait_for_selector('#loss-plot .main-svg')
                            page.wait_for_selector('#convergence-plot .main-svg')
                        if view == 'network':
                            node_select = page.get_by_label('Inspect node', exact=True)
                            edge_select = page.get_by_label('Inspect edge', exact=True)
                            assert node_select.locator('option').count() == page.locator('#network-svg .node').count() + 1
                            assert edge_select.locator('option').count() == page.locator('#network-svg .edge').count() + 1
                            keyboard_choice(node_select)
                            assert node_select.input_value() == '0'
                            assert 'index: 0' in page.locator('#layer-info').inner_text()
                            assert 'Node: input' in page.locator('#network-selection').inner_text()
                            keyboard_choice(edge_select)
                            page.wait_for_selector('#edge-spline-plot .main-svg')
                            assert edge_select.input_value() == '0'
                            assert page.locator('#network-svg .edge.selected').count() == 1
                            assert 'Sampled full-edge RMS' in page.locator('#network-selection').inner_text()
                            edge = page.evaluate('({weight: kanApp.networkViz.selectedEdge.weight, samples: document.querySelector("#edge-spline-plot").data[0].y})')
                            rms = math.sqrt(sum(value * value for value in edge['samples']) / len(edge['samples']))
                            assert abs(edge['weight'] - rms) < 1e-12
                            page.locator('#network-svg .node').last.click()
                            assert page.locator('#network-svg .node.selected').count() == 1
                            assert node_select.input_value() != '0'
                            keyboard_records.append({'model': model, 'viewport_width': width, 'node_selection': node_select.input_value(), 'edge_selection': edge_select.input_value(), 'sampled_edge_rms': rms, 'sample_count': len(edge['samples'])})
                            if width == 1440 and model == 'model_2d':
                                check_rms_width(page)
                            if width == 1440 and model == 'model_complex':
                                check_network_rotation(page)
                        elif view == 'splines':
                            if width == 1440:
                                for point in PROBE_POINTS[model]:
                                    check_probe_point(page, *point)
                                if model == 'model_1d':
                                    check_center_press(page)
                            keyboard_choice(page.get_by_label('layer:', exact=True))
                            keyboard_choice(page.get_by_label('connection:', exact=True))
                            selected = page.evaluate('({layer: kanApp.splineViz.selectedLayer, connection: kanApp.splineViz.selectedConnection, plot_points: document.querySelector("#spline-plot").data[0].y.length})')
                            assert selected['layer'] == 1
                            assert selected['plot_points'] > 0
                            assert selected['connection'] == page.locator('#connection-select').input_value()
                            keyboard_records.append({'model': model, 'viewport_width': width, 'edge_function_selection': selected})
                        elif view == 'inference':
                            sliders = page.locator('#input-sliders input[type=range]')
                            initial = page.locator('#current-output').inner_text()
                            for index in range(sliders.count()):
                                slider = page.get_by_label(f'input {index}:', exact=True)
                                slider.focus()
                                slider.press('Home')
                                for _ in range(27 if index == 0 else 16):
                                    slider.press('ArrowRight')
                            page.wait_for_function('window.kanApp.inferenceEngine.currentInput[0] === 0.7')
                            check_inference_graph(page)
                            state = page.evaluate('({input: kanApp.inferenceEngine.currentInput, output: kanApp.inferenceEngine.currentOutput, target: kanApp.inferenceEngine.targetOutput, target_id: kanApp.currentModel.metadata.target_id, displayed_output: document.querySelector("#current-output").textContent, displayed_target: document.querySelector("#target-output").textContent, activations: kanApp.inferenceEngine.evaluation.activations, activation_labels: [...document.querySelectorAll("#inference-svg .activation-text")].map(node => node.textContent), activation_means: document.querySelector("#activation-plot").data[0].y})')
                            x = state['input'][0]
                            y = state['input'][1] if len(state['input']) > 1 else 0
                            expected = {'model_1d': math.sin(3*x) + 0.3*math.cos(10*x), 'model_2d': math.sin(x)*math.exp(-y*y), 'model_complex': math.sin(x*y) + 0.5*math.tanh(x-y)}[model]
                            assert abs(state['target'] - expected) < 1e-12, state
                            assert state['displayed_output'] != initial, state
                            assert abs(float(state['displayed_output']) - state['output']) <= 0.000501, state
                            assert math.isfinite(state['output'])
                            flattened = [value for layer in state['activations'] for value in layer]
                            assert len(flattened) == len(state['activation_labels'])
                            assert all(abs(float(label) - value) <= 0.000501 for label, value in zip(state['activation_labels'], flattened))
                            for layer, mean in zip(state['activations'], state['activation_means']):
                                assert abs(mean - sum(abs(value) for value in layer) / len(layer)) < 1e-12
                            details = page.locator('#inference-values')
                            summary = page.get_by_text('Read numerical activations and edge contributions', exact=True)
                            summary.focus()
                            summary.press('Enter')
                            assert details.get_attribute('open') is not None
                            evaluation = page.evaluate('kanApp.inferenceEngine.evaluation')
                            accessible_before = numerical_observation(page, evaluation)
                            first_slider = page.get_by_label('input 0:', exact=True)
                            first_slider.focus()
                            first_slider.press('ArrowRight')
                            page.wait_for_function('kanApp.inferenceEngine.currentInput[0] === 0.8')
                            accessible_after = numerical_observation(page, page.evaluate('kanApp.inferenceEngine.evaluation'))
                            assert accessible_before != accessible_after
                            first_slider.press('ArrowLeft')
                            page.wait_for_function('kanApp.inferenceEngine.currentInput[0] === 0.7')
                            numerical_observation(page, page.evaluate('kanApp.inferenceEngine.evaluation'))
                            state['accessible_tables'] = {'before': accessible_before, 'after_slider_change': accessible_after}
                            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                            summary.focus()
                            summary.press('Enter')
                            assert details.get_attribute('open') is None
                            records.append({'model': model, 'viewport_width': width, 'views': VIEWS, **state})
                        else:
                            training = page.evaluate('({actual: document.querySelector("#loss-plot").data[0].y, expected: kanApp.currentModel.training_history.train_loss, traces: document.querySelector("#loss-plot").data.map(trace => trace.name), stats: document.querySelector("#stats-content").textContent})')
                            assert training['actual'] == training['expected']
                            assert len(training['actual']) > 0
                            assert training['traces'] == ['training loss']
                            assert 'no data' not in training['stats']
                            records[-1]['training_points'] = len(training['actual'])
                        guide_button.focus()
                        guide_button.press('ArrowRight')
                        layouts.append(layout_observation(page, model, view, width))
            motion_records = []
            for view in ['network', 'inference']:
                page.emulate_media(reduced_motion='no-preference')
                page.select_option('#visualization-mode', view)
                assert EXPLANATIONS[view] in page.locator('#view-explanation').inner_text()
                play = page.locator('#play-button')
                play.focus()
                play.press('Enter')
                assert play.get_attribute('aria-pressed') == 'true'
                if view == 'inference':
                    page.wait_for_function('kanApp.inferenceEngine.currentInput[0] !== 0')
                else:
                    page.wait_for_selector('#network-svg .data-particle')
                page.emulate_media(reduced_motion='reduce')
                page.wait_for_function('document.querySelector("#play-button").disabled && !kanApp.isAnimating')
                assert play.get_attribute('aria-pressed') == 'false'
                motion = page.evaluate('({view: kanApp.currentMode, reduced_motion: matchMedia("(prefers-reduced-motion: reduce)").matches, network_timer: kanApp.networkViz.animation, inference_timer: kanApp.inferenceEngine.animationInterval ?? null, particles: document.querySelectorAll(".data-particle").length, spinner_animation: getComputedStyle(document.querySelector(".spinner")).animationName})')
                assert motion['network_timer'] is None and motion['inference_timer'] is None
                assert motion['particles'] == 0 and motion['spinner_animation'] == 'none'
                if view == 'inference':
                    slider = page.get_by_label('input 0:', exact=True)
                    slider.focus()
                    slider.press('Home')
                    slider.press('ArrowRight')
                    page.wait_for_function('kanApp.inferenceEngine.currentInput[0] === -1.9')
                motion_records.append(motion)
            page.set_viewport_size({'width': 1440, 'height': 1100})
            page.emulate_media(reduced_motion='no-preference')
            check_model_order(page, url)
            page.select_option('#visualization-mode', 'inference')
            check_inference_graph(page)  # Zero follows the nonnegative color.
            slider = page.get_by_label('input 0:', exact=True)
            slider.press('End')
            for _ in range(10):
                slider.press('ArrowLeft')
            assert slider.input_value() == '1' and float(page.locator('#current-output').inner_text()) < 0
            check_inference_graph(page)
            assert all(path.startswith('/kan-visualizer/') for path in local_paths), local_paths
            for filename in ['datasets.json', 'model_1d.json', 'model_2d.json', 'model_complex.json']:
                assert f'/kan-visualizer/data/{filename}' in local_paths, local_paths
            assert not errors, errors
            assert not failed_requests, failed_requests
            assert not bad_responses, bad_responses
            screenshot = ROOT / '_smoke/pages-inference.png'
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshot), full_page=True, animations='disabled')
            report = {'url': url, 'browser': f'Playwright Chromium {browser.version}', 'headless': True, 'viewport': {'width': 1440, 'height': 1100}, 'tested_viewport_widths': [1440, 390, 320], 'console_errors': errors, 'failed_requests': failed_requests, 'http_errors': bad_responses, 'local_request_paths': sorted(set(local_paths)), 'models': records, 'layouts': layouts, 'keyboard_selections': keyboard_records, 'reduced_motion': motion_records, 'screenshot': '_smoke/pages-inference.png', 'export_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / 'web/data').glob('*.json'))}}
            (ROOT / '_smoke/browser_pages.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report, indent=2))
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
