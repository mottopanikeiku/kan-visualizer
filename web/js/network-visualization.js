// network visualization module
class NetworkVisualization {
    constructor(rememberEdge) {
        this.rememberEdge = rememberEdge;
        this.svg = d3.select('#network-svg');
        new ResizeObserver(([{ target }]) => {
            const { width, height } = target.viewBox.baseVal;
            if (target.clientWidth !== width || target.clientHeight !== height) this.positionNetwork();
        }).observe(this.svg.node());
        this.nodes = [];
        this.edges = [];
        this.animation = null;
        this.selectedEdge = null;
    }

    render(model, selection) {
        this.stopAnimation();
        this.model = model;
        document.getElementById('layer-info').textContent = '';

        this.svg.selectAll('*').remove();
        this.createNetworkLayout(model);
        this.drawNetwork();
        this.positionNetwork();
        this.setupSelectionControls();
        this.selectEdge(selection && this.edges.find(edge =>
            edge.layerIdx === selection.layer && edge.sourceIdx === selection.input && edge.targetIdx === selection.output
        ));
    }
    setupSelectionControls() {
        const nodeSelect = document.getElementById('network-node-select');
        const edgeSelect = document.getElementById('network-edge-select');
        nodeSelect.replaceChildren(new Option('Choose a node', ''));
        edgeSelect.replaceChildren(new Option('Choose an edge', ''));
        this.nodes.forEach(node => {
            nodeSelect.add(new Option(this.nodeName(node), String(node.id)));
        });
        this.edges.forEach(edge => {
            edgeSelect.add(new Option(`layer ${edge.layerIdx + 1}, input ${edge.sourceIdx} → output ${edge.targetIdx}`, String(edge.id)));
        });
        nodeSelect.onchange = () => this.selectNode(nodeSelect.value === '' ? null : this.nodes[Number(nodeSelect.value)]);
        edgeSelect.onchange = () => this.selectEdge(edgeSelect.value === '' ? null : this.edges[Number(edgeSelect.value)]);
    }

    // Node layer L is the output of edge layer L, matching the h{L}_i labels and inference tables.
    nodeName(node) {
        return node.layer === 0 ? `input, node ${node.index}` : `${node.type}, layer ${node.layer}, node ${node.index}`;
    }

    createNetworkLayout(model) {
        this.nodes = [];
        this.edges = [];

        const architecture = model.metadata.architecture;
        const layerCount = architecture.length;

        // create nodes
        let nodeId = 0;
        for (let layerIdx = 0; layerIdx < layerCount; layerIdx++) {
            const nodeCount = architecture[layerIdx];
            this.svg.append('text')
                .attr('class', 'layer-label')
                .attr('y', 24)
                .attr('text-anchor', 'middle');

            for (let nodeIdx = 0; nodeIdx < nodeCount; nodeIdx++) {
                this.nodes.push({
                    id: nodeId++,
                    layer: layerIdx,
                    index: nodeIdx,
                    type: layerIdx === 0 ? 'input' :
                        layerIdx === layerCount - 1 ? 'output' : 'hidden'
                });
            }
        }

        // create edges
        let edgeId = 0;
        for (let layerIdx = 0; layerIdx < layerCount - 1; layerIdx++) {
            const sourceNodes = this.nodes.filter(n => n.layer === layerIdx);
            const targetNodes = this.nodes.filter(n => n.layer === layerIdx + 1);

            sourceNodes.forEach(source => {
                targetNodes.forEach(target => {
                    this.edges.push({
                        id: edgeId++,
                        source: source,
                        target: target,
                        layerIdx: layerIdx,
                        sourceIdx: source.index,
                        targetIdx: target.index,
                        weight: this.getEdgeWeight(model, layerIdx, source.index, target.index)
                    });
                });
            });
        }
    }

    getEdgeWeight(model, layerIdx, sourceIdx, targetIdx) {
        const data = Utils.edgeSamples(model.layers[layerIdx], sourceIdx, targetIdx);
        return Utils.sampleRms(data.y_values);
    }

    drawNetwork() {
        // Calculate weight scale
        const maxWeight = Math.max(...this.edges.map(e => e.weight), 0.1);
        const weightScale = d3.scaleLinear().domain([0, maxWeight]).range([0.3, 1]);
        const widthScale = d3.scaleLinear().domain([0, maxWeight]).range([1, 4]);

        this.svg.selectAll('.edge')
            .data(this.edges)
            .enter()
            .append('line')
            .attr('class', 'edge')
            .attr('stroke', '#8294b1')
            .attr('stroke-width', d => widthScale(d.weight))
            .attr('opacity', d => weightScale(d.weight))
            .attr('stroke-linecap', 'round')
            .on('click', (event, d) => this.selectEdge(d));

        const nodeGroups = this.svg.selectAll('.node-group')
            .data(this.nodes)
            .enter()
            .append('g')
            .attr('class', 'node-group');

        nodeGroups.append('title').text(d => this.nodeName(d));
        nodeGroups.append('circle')
            .attr('class', d => `node node-${d.type}`)
            .on('click', (event, d) => this.selectNode(d));

        nodeGroups.append('text')
            .attr('class', 'node-label')
            .attr('dy', '0.35em')
            .attr('text-anchor', 'middle')
            .attr('pointer-events', 'none')
            .text(d => d.index);
    }

    // Resize the existing marks, not the model, menus or selection.
    positionNetwork() {
        const { clientWidth: width, clientHeight: height } = this.svg.node();
        if (!width || !height) return;
        this.svg.attr('viewBox', `0 0 ${width} ${height}`);
        const { architecture } = this.model.metadata;
        const layerWidth = width / architecture.length;
        const layerX = i => layerWidth * (i + 0.5);
        const radius = Math.min(20, layerWidth * 0.27, (height - 32) / ((Math.max(...architecture) + 1) * 3));
        this.svg.selectAll('.layer-label')
            .attr('x', (_, i) => layerX(i))
            .text((_, i) => i === 0 ? 'Input' : i === architecture.length - 1 ? 'Output' :
                layerWidth < 80 ? `H${i}` : `Hidden ${i}`);
        for (const node of this.nodes) {
            node.x = layerX(node.layer);
            node.y = 32 + (height - 32) * (node.index + 1) / (architecture[node.layer] + 1);
        }
        this.svg.selectAll('.node-group').attr('transform', d => `translate(${d.x}, ${d.y})`);
        this.svg.selectAll('.node').attr('r', radius);
        this.svg.selectAll('.node-label').attr('font-size', Math.min(13, radius * 1.2));
        this.svg.selectAll('.edge')
            .attr('x1', d => d.source.x)
            .attr('y1', d => d.source.y)
            .attr('x2', d => d.target.x)
            .attr('y2', d => d.target.y);
        if (this.animation) this.startAnimation();
    }

    selectEdge(edge) {
        this.selectedEdge = edge;
        this.rememberEdge(edge && { layer: edge.layerIdx, input: edge.sourceIdx, output: edge.targetIdx });
        document.getElementById('network-edge-select').value = edge ? String(edge.id) : '';
        document.getElementById('edge-details').hidden = !edge;
        this.svg.selectAll('.edge').classed('selected', d => d === edge);
        this.svg.selectAll('.node').classed('endpoint', d => edge && (d === edge.source || d === edge.target));
        const status = document.getElementById('network-selection');
        if (!edge) {
            status.textContent = 'Choose an edge to preview its function.';
            return;
        }
        status.textContent = `Edge: layer ${edge.layerIdx + 1}, input ${edge.sourceIdx} to output ${edge.targetIdx}. Sampled full-edge RMS ${edge.weight.toFixed(4)}.`;
        const data = Utils.edgeSamples(this.model.layers[edge.layerIdx], edge.sourceIdx, edge.targetIdx);
        this.plotEdgeSpline(data);
    }

    selectNode(node) {
        document.getElementById('network-node-select').value = node ? String(node.id) : '';
        this.svg.selectAll('.node').classed('selected', d => d === node);
        this.svg.selectAll('.edge').classed('connected', d => node && (d.source === node || d.target === node));
        document.getElementById('network-selection').textContent = node ? `Node: ${this.nodeName(node)}.` : '';
        document.getElementById('layer-info').textContent = node ?
            `${node.type} · layer: ${node.layer || 'input'} · index: ${node.index}` : '';
    }

    plotEdgeSpline(data) {
        const trace = {
            x: data.x_values,
            y: data.y_values,
            type: 'scatter',
            mode: 'lines',
            line: {
                color: '#667eea',
                width: 3
            },
            name: 'full edge contribution'
        };

        const layout = {
            margin: { t: 20, r: 20, b: 40, l: 40 },
            xaxis: { title: 'input' },
            yaxis: { title: 'edge contribution' },
            showlegend: false,
            height: 200
        };

        // A hidden preview misses Plotly's resize events. Measure it afresh when shown.
        Plotly.newPlot('edge-spline-plot', [trace], layout, {
            displayModeBar: false,
            responsive: true
        });
    }

    startAnimation() {
        this.stopAnimation();
        let pathIndex = 0;
        const layerCount = this.model.metadata.architecture.length;
        const animatePath = () => {
            // Deterministic illustration of connectivity, not an activation measurement.
            const path = Array.from({ length: layerCount }, (_, layer) => {
                const nodes = this.nodes.filter(node => node.layer === layer);
                return nodes[(pathIndex + layer) % nodes.length];
            });
            pathIndex++;
            const particle = this.svg.append('circle')
                .attr('class', 'data-particle')
                .attr('r', 5)
                .attr('fill', '#ff6b6b')
                .attr('cx', path[0].x)
                .attr('cy', path[0].y);
            let transition = particle.transition();
            for (let layer = 1; layer < path.length; layer++) {
                transition = transition.duration(500).ease(d3.easeCubicInOut)
                    .attr('cx', path[layer].x).attr('cy', path[layer].y).transition();
            }
            transition.duration(200).attr('opacity', 0).remove();
        };
        this.animation = setInterval(animatePath, layerCount * 500 + 500);
        animatePath();
    }

    stopAnimation() {
        if (this.animation) {
            clearInterval(this.animation);
            this.animation = null;
        }

        if (this.svg) {
            this.svg.selectAll('.data-particle').interrupt().remove();
        }

        console.log('network animation stopped');
    }
} 