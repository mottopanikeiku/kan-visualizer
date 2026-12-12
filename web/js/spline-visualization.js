// Gaussian-RBF edge function visualization; historical class/DOM names are internal.
class SplineVisualization {
    constructor(rememberEdge) {
        this.rememberEdge = rememberEdge;
        this.slider = document.getElementById('probe-x');
        this.plot = document.getElementById('spline-plot');
        this.formatInput = new Intl.NumberFormat('en', { minimumFractionDigits: 2, maximumFractionDigits: 9 }).format;
        this.slider.addEventListener('input', () => this.moveProbe());
        // step="any" keeps off-grid plot coordinates. Keep arrow steps at one hundredth.
        const steps = { ArrowLeft: -0.01, ArrowDown: -0.01, ArrowRight: 0.01, ArrowUp: 0.01 };
        this.slider.addEventListener('keydown', event => {
            if (!steps[event.key]) return;
            event.preventDefault();
            this.slider.value = (this.argument + steps[event.key]).toFixed(15);
            this.moveProbe();
        });
    }

    render(model, edge) {
        if (model !== this.model) this.argument = 0;
        this.model = model;
        this.selectedLayer = edge ? edge.layer : 0;
        this.selectedConnection = edge ? `${edge.input}-${edge.output}` : '0-0';
        this.populateLayerSelect();
        this.populateConnectionSelect();
        this.renderSpline();
    }

    populateLayerSelect() {
        const select = document.getElementById('layer-select');
        select.innerHTML = '';
        this.model.layers.forEach((layer, i) => {
            const option = document.createElement('option');
            option.value = i;
            option.textContent = `layer ${i + 1} (${layer.input_features} → ${layer.output_features})`;
            select.appendChild(option);
        });
        select.value = this.selectedLayer;
        select.onchange = event => this.selectLayer(Number(event.target.value));
    }

    populateConnectionSelect() {
        const select = document.getElementById('connection-select');
        select.innerHTML = '';
        const layer = this.model.layers[this.selectedLayer];
        for (let i = 0; i < layer.input_features; i++) {
            for (let j = 0; j < layer.output_features; j++) {
                const option = document.createElement('option');
                option.value = `${i}-${j}`;
                option.textContent = `input ${i} → output ${j}`;
                select.appendChild(option);
            }
        }
        select.value = this.selectedConnection;
        select.onchange = event => this.selectConnection(event.target.value);
    }

    selectLayer(layerIdx) {
        this.selectedLayer = layerIdx;
        this.selectedConnection = '0-0';
        this.populateConnectionSelect();
        this.renderSpline();
    }

    selectConnection(connection) {
        this.selectedConnection = connection;
        this.renderSpline();
    }

    renderSpline() {
        const layer = this.model.layers[this.selectedLayer];
        const [inputIdx, outputIdx] = this.selectedConnection.split('-').map(Number);
        this.rememberEdge({ layer: this.selectedLayer, input: inputIdx, output: outputIdx });
        const data = Utils.edgeSamples(layer, inputIdx, outputIdx);
        this.probe = KANForward.edgeProbe(layer, inputIdx, outputIdx);
        this.slider.min = Math.min(...data.x_values);
        this.slider.max = Math.max(...data.x_values);
        this.slider.value = this.argument;
        this.plotSplineFunction(layer, data);
        this.updateSplineInfo(layer, inputIdx, outputIdx, data);
    }

    formatProbe(x, { base, gaussian, total }) {
        const signed = value => (value > 0 ? '+' : '') + value.toFixed(5);
        return { input: this.formatInput(x), base: signed(base), gaussian: signed(gaussian), total: signed(total) };
    }

    readProbe() {
        const x = this.argument;
        const terms = this.probe(x);
        const { base, gaussian, total, clamped } = terms;
        const text = this.formatProbe(x, terms);
        document.getElementById('probe-input').textContent = text.input;
        document.getElementById('probe-base').textContent = text.base;
        document.getElementById('probe-rbf').textContent = text.gaussian;
        document.getElementById('probe-total').textContent = text.total;
        const note = document.getElementById('probe-clamp');
        note.classList.toggle('clamped', clamped !== x);
        note.textContent = clamped === x
            ? `Both branches use ${text.input}. Move beyond the outer centers to see clamping.`
            : `Gaussian input held at ${this.formatInput(clamped)}. The base still uses ${text.input}.`;
        this.slider.setAttribute('aria-valuetext',
            `${text.input}, base ${text.base}, Gaussian ${text.gaussian}, sum ${text.total}`);
        return { x: [x, x, x], y: [base, gaussian, total] };
    }

    moveProbe(x = this.slider.valueAsNumber) {
        this.argument = x;
        const point = this.readProbe();
        Plotly.update(this.plot, { x: [point.x], y: [point.y] },
            { 'shapes[0].x0': x, 'shapes[0].x1': x }, [4]);
    }

    plotSplineFunction(layer, data) {
        const x = data.x_values;
        const base = [];
        const gaussian = [];
        // Centers and curve samples have different x coordinates, even a pixel apart.
        const tooltip = (title, sample, terms) => {
            const text = this.formatProbe(sample, terms);
            return `<b>${title}: ${text.input}</b><br>Scaled base: ${text.base}` +
                `<br>Gaussian RBF: ${text.gaussian}<br>Full edge: ${text.total}`;
        };
        const hovertext = [];
        for (const sample of x) {
            const terms = this.probe(sample);
            base.push(terms.base);
            gaussian.push(terms.gaussian);
            hovertext.push(tooltip('Edge input', sample, terms));
        }
        const line = (name, y, color, dash, width) => ({
            x, y, name, mode: 'lines', line: { color, dash, width }, hovertext, hoverinfo: 'text'
        });
        const traces = [
            line('Full edge', data.y_values, '#3547a8', 'solid', 3.5),
            line('Scaled base', base, '#00766c', 'dash', 2.5),
            line('Gaussian RBF', gaussian, '#b45309', 'dot', 2.5),
            {
                x: layer.grid_points, y: layer.grid_points.map(() => 0), yaxis: 'y2',
                mode: 'markers', marker: { color: '#45546b', size: 8, symbol: 'diamond' },
                hovertext: layer.grid_points.map(center => tooltip('Center', center, this.probe(center))),
                hoverinfo: 'text'
            },
            {
                ...this.readProbe(), mode: 'markers', hoverinfo: 'skip',
                marker: { color: ['#00766c', '#b45309', '#3547a8'], size: [10, 10, 12],
                    line: { color: 'white', width: 2 } }
            }
        ];
        const cursor = this.argument;
        const shade = (x0, x1) => ({
            type: 'rect', x0, x1, yref: 'paper', y0: 0, y1: 1, layer: 'below',
            fillcolor: 'rgba(255, 221, 166, 0.35)', line: { width: 0 }
        });
        const [lo, hi] = layer.grid_range;
        // Leave room for the end markers without rescaling the axis as the probe moves.
        const margin = (this.slider.max - this.slider.min) * 0.04;
        const range = [Number(this.slider.min) - margin, Number(this.slider.max) + margin];
        const layout = {
            showlegend: false, hovermode: 'closest',
            hoverlabel: { align: 'left', bgcolor: '#17243a', font: { color: 'white' } },
            // Share the input axis, but keep diamonds and nearby samples out of each other's hit tests.
            xaxis: { title: 'Edge input', range, anchor: 'y2', gridcolor: '#d8e1ed', zerolinecolor: '#aab8ca' },
            yaxis: { title: 'Contribution', domain: [0.13, 1], gridcolor: '#d8e1ed', zerolinecolor: '#aab8ca' },
            yaxis2: { domain: [0, 0.1], range: [-1, 1], visible: false, fixedrange: true },
            shapes: [
                { type: 'line', x0: cursor, x1: cursor, yref: 'paper', y0: 0, y1: 1,
                    line: { color: '#17243a', width: 1.5, dash: 'dot' }, layer: 'below' },
                shade(range[0], lo), shade(hi, range[1])
            ],
            plot_bgcolor: '#f8faff', margin: { t: 20, r: 16, b: 48, l: 56 }
        };
        Plotly.newPlot(this.plot, traces, layout, {
            displayModeBar: 'hover',
            modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d'],
            responsive: true
        });
        this.bindProbeEvents();
    }

    bindProbeEvents() {
        const select = x => {
            // Native range controls can shorten the decimal even with step="any".
            this.slider.value = x;
            this.moveProbe(x);
        };
        const row = '.xy2 .nsewdrag';
        this.plot.onpointerover = event => {
            this.plot.classList.toggle('over-centers', event.target.matches(row));
        };
        // Plotly can dispatch a stale hover point or skip plotly_click during
        // a quick move between panels. Resolve the release in current pixels.
        const curve = '.xy .nsewdrag';
        const selectSample = event => {
            const { xaxis, yaxis } = this.plot._fullLayout;
            const rect = this.plot.querySelector(curve).getBoundingClientRect();
            if (event.clientX < rect.left || event.clientX > rect.right ||
                event.clientY < rect.top || event.clientY > rect.bottom) return;
            const px = (event.clientX - rect.left) * xaxis._length / rect.width;
            const py = (event.clientY - rect.top) * yaxis._length / rect.height;
            let closest = this.plot._fullLayout.hoverdistance ** 2;
            let sample;
            // All three curves use the same x samples. Ignore the movable cursor.
            for (const [i, x] of this.plot.data[0].x.entries()) {
                const dx = xaxis.l2p(x) - px;
                if (dx * dx >= closest) continue;
                for (let trace = 0; trace < 3; trace++) {
                    const dy = yaxis.l2p(this.plot.data[trace].y[i]) - py;
                    const distance = dx * dx + dy * dy;
                    if (distance < closest) {
                        closest = distance;
                        sample = x;
                    }
                }
            }
            if (sample !== undefined) select(sample);
        };

        // Plotly receives events on a transparent drag surface above the SVG paths.
        const inside = (marker, event) => marker.isPointInFill(
            new DOMPoint(event.clientX, event.clientY).matrixTransform(marker.getScreenCTM().inverse())
        );
        let press;
        this.plot.onpointerdown = event => {
            if (!event.isPrimary || event.button !== 0) return;
            // Touch has no mouseout to clear the previous preview and pending Plotly hover.
            if (event.pointerType === 'touch') Plotly.Fx.unhover(this.plot);
            if (event.target.matches(curve)) {
                // Plotly covers the document while dragging. Observe the gesture
                // above that cover without taking its events away from zoom.
                const watch = new AbortController();
                press = { down: event, watch };
                for (const name of ['pointermove', 'pointerup', 'pointercancel']) {
                    document.addEventListener(name, track, { capture: true, signal: watch.signal });
                }
                return;
            }
            if (!event.target.matches(row)) return;
            for (const marker of this.plot.querySelectorAll('.xy2 .point')) {
                if (!inside(marker, event)) continue;
                event.target.setPointerCapture(event.pointerId);
                press = { marker, down: event };
                break;
            }
        };
        const track = event => {
            if (press?.down.pointerId !== event.pointerId) return;
            const { marker, down } = press;
            // Match Plotly's drag threshold, including a drag that returns to its start.
            const dragged = Math.max(Math.abs(event.clientX - down.clientX), Math.abs(event.clientY - down.clientY)) >= 8;
            if (event.type === 'pointermove' && !dragged) return;
            press.watch?.abort();
            press = null;
            if (event.type !== 'pointerup' || dragged || !down.target.isConnected) return;
            if (!marker) selectSample(event);
            else if (inside(marker, event)) select(marker.__data__.x);
        };
        this.plot.onpointermove = track;
        this.plot.onpointerup = track;
        this.plot.onlostpointercapture = track;
        this.plot.onpointercancel = track;
    }

    updateSplineInfo(layer, inputIdx, outputIdx, data) {
        const coefficients = layer.rbf_coefficients[outputIdx][inputIdx];
        const scaler = layer.rbf_scalers === null ? 1 : layer.rbf_scalers[outputIdx][inputIdx];
        document.getElementById('function-equation').innerHTML = `
            <strong>full edge function:</strong><br>
            f(x) = scale_base × base_weight × ${layer.base_activation}(x)<br>
            + scale_rbf × rbf_scaler × Σ cₖ exp(−(clamp(x) − μₖ)² / (2σ²))<br><br>
            base_weight = ${layer.base_weights[outputIdx][inputIdx].toFixed(4)}<br>
            scale_base = ${layer.scale_base.toFixed(4)}<br>
            scale_rbf = ${layer.scale_rbf.toFixed(4)}<br>
            rbf_scaler = ${scaler.toFixed(4)}${layer.rbf_scalers === null ? ' (standalone scaling disabled)' : ''}<br>
            σ = ${layer.basis_sigma.toFixed(4)}<br>
            clamp range = [${layer.grid_range.join(', ')}] (RBF branch only)<br>
            RBF coefficients = [${coefficients.map(c => c.toFixed(3)).join(', ')}]
        `;
        const min = Math.min(...data.y_values);
        const max = Math.max(...data.y_values);
        document.getElementById('function-stats').innerHTML = `
            <h3>Across ${data.y_values.length} exported samples</h3>
            <div class="stat-item"><span>Full-edge RMS</span><strong>${Utils.sampleRms(data.y_values).toFixed(4)}</strong></div>
            <div class="stat-item"><span>Output range</span><strong>[${min.toFixed(3)}, ${max.toFixed(3)}]</strong></div>
            <div class="stat-item"><span>Input range</span><strong>[${this.slider.min}, ${this.slider.max}]</strong></div>
            <div class="stat-item"><span>Gaussian centers</span><strong>${layer.grid_points.length}</strong></div>
        `;
    }
}
