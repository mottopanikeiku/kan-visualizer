// inference engine for live kan predictions
class InferenceEngine {
    constructor() {
        this.model = null;
        this.dataset = null;
        this.currentInput = [];
        this.currentOutput = 0;
        this.targetOutput = 0;
    }
    
    render(model, dataset) {
        this.stopAnimation();
        console.log('rendering inference engine...');
        
        this.model = model;
        this.dataset = dataset;
        
        // setup input controls
        this.setupInputControls();
        
        // setup inference network
        this.setupInferenceNetwork();
        this.setupNumericalTables();
        
        // initial prediction
        this.updatePrediction();
        
        console.log('inference engine ready');
    }
    
    setupInputControls() {
        const inputDim = this.model.metadata.architecture[0];
        const slidersContainer = document.getElementById('input-sliders');
        
        slidersContainer.innerHTML = '';
        this.currentInput = new Array(inputDim).fill(0);
        
        for (let i = 0; i < inputDim; i++) {
            const sliderContainer = document.createElement('div');
            sliderContainer.className = 'slider-container';
            
            const label = document.createElement('label');
            label.textContent = `input ${i}:`;
            label.htmlFor = `input-${i}`;
            
            const slider = document.createElement('input');
            slider.id = `input-${i}`;
            slider.setAttribute('aria-describedby', 'view-explanation');
            slider.type = 'range';
            slider.min = '-2';
            slider.max = '2';
            slider.step = '0.1';
            slider.value = '0';
            slider.addEventListener('input', (e) => {
                this.currentInput[i] = parseFloat(e.target.value);
                this.updatePrediction();
            });
            
            const valueDisplay = document.createElement('span');
            valueDisplay.textContent = '0.0';
            valueDisplay.className = 'value-display';
            
            slider.addEventListener('input', (e) => {
                valueDisplay.textContent = parseFloat(e.target.value).toFixed(1);
            });
            
            sliderContainer.appendChild(label);
            sliderContainer.appendChild(slider);
            sliderContainer.appendChild(valueDisplay);
            slidersContainer.appendChild(sliderContainer);
        }
    }
    
    setupInferenceNetwork() {
        const container = document.getElementById('inference-network');
        const architecture = this.model.metadata.architecture;
        const layerCount = architecture.length;
        const width = 340;
        // Each row fits a 13px label above a circle of radius at most 7.
        const height = 38 * Math.max(...architecture);
        const nodeX = layer => 30 + (width - 60) * layer / (layerCount - 1);
        const nodeY = (layer, index) => height * (index + 0.5) / architecture[layer] + 8;

        container.innerHTML = '<svg id="inference-svg" role="img" aria-label="Actual activations and signed edge contributions" aria-describedby="inference-legend"></svg>';
        const svg = d3.select('#inference-svg').attr('viewBox', `0 0 ${width} ${height}`);
        const connections = svg.append('g');
        
        // draw layers
        for (let layerIdx = 0; layerIdx < layerCount; layerIdx++) {
            const nodeCount = architecture[layerIdx];
            for (let nodeIdx = 0; nodeIdx < nodeCount; nodeIdx++) {
                const x = nodeX(layerIdx);
                const y = nodeY(layerIdx, nodeIdx);
                
                svg.append('circle')
                    .attr('class', `inference-node layer-${layerIdx}`)
                    .datum({ layer: layerIdx, index: nodeIdx })
                    .attr('cx', x)
                    .attr('cy', y)
                    .append('title');
                
                // add activation value text
                svg.append('text')
                    .attr('class', `activation-text node-${layerIdx}-${nodeIdx}`)
                    .attr('x', x)
                    .attr('y', y - 12)
                    .attr('text-anchor', 'middle');
            }
        }
        
        // draw connections
        for (let layerIdx = 0; layerIdx < layerCount - 1; layerIdx++) {
            const sourceCount = architecture[layerIdx];
            const targetCount = architecture[layerIdx + 1];
            
            for (let i = 0; i < sourceCount; i++) {
                for (let j = 0; j < targetCount; j++) {
                    connections.append('line')
                        .attr('class', `inference-edge edge-${layerIdx}-${i}-${j}`)
                        .datum({ layer: layerIdx, input: i, output: j })
                        .attr('x1', nodeX(layerIdx))
                        .attr('y1', nodeY(layerIdx, i))
                        .attr('x2', nodeX(layerIdx + 1))
                        .attr('y2', nodeY(layerIdx + 1, j))
                        .append('title');
                }
            }
        }
    }
    
    signColor(value) {
        return value < 0 ? 'var(--negative)' : 'var(--primary)';
    }
    
    updatePrediction() {
        document.getElementById('current-input').textContent =
            `[${this.currentInput.map(x => x.toFixed(1)).join(', ')}]`;
        this.evaluation = this.forwardPass(this.currentInput);
        this.currentOutput = this.evaluation.output[0];
        const output = document.getElementById('current-output');
        output.textContent = this.evaluation.output.map(value => value.toFixed(3)).join(', ');
        output.style.color = this.signColor(this.currentOutput);
        this.targetOutput = this.computeTargetOutput();
        document.getElementById('target-output').textContent =
            `target (${this.model.metadata.target_id}): ${this.targetOutput.toFixed(3)}`;
        this.updateNetworkActivations();
        this.updateNumericalTables();
        this.updateActivationFlow();
    }

    setupNumericalTables() {
        const activationBody = document.getElementById('activation-values');
        const edgeBody = document.getElementById('edge-values');
        activationBody.replaceChildren();
        edgeBody.replaceChildren();
        const appendRow = (body, label) => {
            const row = document.createElement('tr');
            const heading = document.createElement('th');
            heading.scope = 'row';
            heading.textContent = label;
            const value = document.createElement('td');
            row.append(heading, value);
            body.appendChild(row);
            return value;
        };
        this.activationCells = this.model.metadata.architecture.map((count, layer) =>
            Array.from({ length: count }, (_, node) => appendRow(
                activationBody, `${layer === 0 ? 'Input' : `Layer ${layer}`}, node ${node}`
            ))
        );
        this.edgeCells = this.model.layers.map((layer, index) =>
            Array.from({ length: layer.output_features }, (_, output) =>
                Array.from({ length: layer.input_features }, (_, input) => appendRow(
                    edgeBody, `Layer ${index + 1}, input ${input}, output ${output}`
                ))
            )
        );
    }

    updateNumericalTables() {
        this.evaluation.activations.forEach((values, layer) =>
            values.forEach((value, node) => {
                this.activationCells[layer][node].textContent = value.toFixed(6);
            })
        );
        this.evaluation.edges.forEach((outputs, layer) =>
            outputs.forEach((inputs, output) =>
                inputs.forEach((value, input) => {
                    this.edgeCells[layer][output][input].textContent = value.toFixed(6);
                })
            )
        );
    }

    forwardPass(input) {
        return KANForward.forward(this.model, input);
    }

    computeTargetOutput() {
        return KANForward.targetValue(this.model.metadata.target_id, this.currentInput);
    }

    updateNetworkActivations() {
        this.evaluation.activations.forEach((values, layer) => {
            values.forEach((value, index) => {
                d3.select(`#inference-svg .node-${layer}-${index}`).text(value.toFixed(3));
            });
        });
        const magnitude = Math.max(...this.evaluation.activations.flat().map(Math.abs), 1e-12);
        const nodes = d3.select('#inference-svg').selectAll('.inference-node');
        const value = node => this.evaluation.activations[node.layer][node.index];
        nodes.attr('r', node => 4 + 3 * Math.abs(value(node)) / magnitude)
            .attr('fill', node => this.signColor(value(node)));
        nodes.select('title').text(node =>
            `${node.layer === 0 ? 'input' : `layer ${node.layer}`}, node ${node.index}: activation ${value(node).toFixed(6)}`
        );
        this.highlightActiveConnections();
    }

    highlightActiveConnections() {
        const magnitude = Math.max(...this.evaluation.edges.flat(2).map(Math.abs), 1e-12);
        const value = edge => this.evaluation.edges[edge.layer][edge.output][edge.input];
        const edges = d3.select('#inference-svg').selectAll('.inference-edge');
        edges.attr('opacity', edge => 0.1 + 0.9 * Math.abs(value(edge)) / magnitude)
            .attr('stroke-width', edge => 1 + 3 * Math.abs(value(edge)) / magnitude)
            .attr('stroke', edge => this.signColor(value(edge)));
        edges.select('title').text(edge =>
            `layer ${edge.layer + 1}, input ${edge.input} → output ${edge.output}: full contribution ${value(edge).toFixed(6)}`
        );
    }

    updateActivationFlow() {
        const plotData = {
            x: this.evaluation.activations.map((_, layer) => layer === 0 ? 'input' : `layer ${layer}`),
            y: this.evaluation.activations.map(values =>
                values.reduce((sum, value) => sum + Math.abs(value), 0) / values.length),
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#3547a8', width: 3 },
            marker: { size: 8 }
        };
        Plotly.newPlot('activation-plot', [plotData], {
            xaxis: { title: 'input / layer' },
            yaxis: { title: 'mean |activation|' },
            margin: { t: 16, r: 24, b: 48, l: 50 },
            height: 200,
            showlegend: false
        }, { displayModeBar: false, responsive: true });
    }
    
    startAnimation() {
        console.log('starting inference animation...');
        this.stopAnimation();
        let tick = 0;
        
        // animate input sliders automatically
        const sliders = document.querySelectorAll('#input-sliders input[type="range"]');
        
        this.animationInterval = setInterval(() => {
            tick++;
            sliders.forEach((slider, i) => {
                const newValue = Math.round(Math.sin(tick / 10 + i) * 15) / 10;
                slider.value = newValue;
                this.currentInput[i] = newValue;
                
                // update display
                const valueDisplay = slider.parentNode.querySelector('.value-display');
                valueDisplay.textContent = newValue.toFixed(1);
            });
            
            this.updatePrediction();
        }, 100);
    }
    
    stopAnimation() {
        if (this.animationInterval) {
            clearInterval(this.animationInterval);
            this.animationInterval = null;
        }
        console.log('inference animation stopped');
    }
} 