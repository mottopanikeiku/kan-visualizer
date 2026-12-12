// main application controller
class KANVisualizer {
    constructor() {
        this.currentModel = null;
        this.currentModelName = null;
        this.requestId = 0;
        this.currentMode = 'network';
        this.datasets = null;
        this.motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
        
        const rememberEdge = edge => { this.selectedEdge = edge; };
        this.networkViz = new NetworkVisualization(rememberEdge);
        this.splineViz = new SplineVisualization(rememberEdge);
        this.inferenceEngine = new InferenceEngine();
        this.trainingViz = new TrainingVisualization();
        
        this.setupEventListeners();
        this.loadData();
    }
    
    setupEventListeners() {
        document.getElementById('model-select').addEventListener('change', e => this.loadModel(e.target.value));
        document.querySelector('#loading-overlay button').addEventListener('click', () => location.reload());
        
        // visualization mode
        document.getElementById('visualization-mode').addEventListener('change', (e) => {
            this.currentMode = e.target.value;
            this.switchMode();
        });
        
        // play button
        document.getElementById('play-button').addEventListener('click', () => {
            this.playAnimation();
        });
        document.querySelectorAll('button[data-view]').forEach(button => {
            button.addEventListener('click', () => {
                this.currentMode = button.dataset.view;
                document.getElementById('visualization-mode').value = this.currentMode;
                this.switchMode();
                if (button.id === 'probe-edge') document.getElementById('probe-x').focus();
            });
        });
        this.motionPreference.addEventListener('change', () => this.stopAnimation());
    }
    
    async fetchJSON(path) {
        const response = await fetch(path);
        if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
        return response.json();
    }

    async loadData() {
        try {
            this.datasets = await this.fetchJSON('data/datasets.json');
        } catch (error) {
            this.showLoading(`Could not load datasets. ${error.message}`);
            return;
        }
        const picker = document.getElementById('model-select');
        picker.disabled = false;
        this.loadModel(picker.value);
    }

    async loadModel(name) {
        // A second request for A supersedes the first even if B never finished.
        const request = ++this.requestId;
        this.showLoading();
        try {
            const model = await this.fetchJSON(`data/${name}.json`);
            if (request !== this.requestId) return;
            KANForward.forward(model, new Array(model.metadata.architecture[0]).fill(0));
            this.currentModel = model;
            this.currentModelName = name;
            this.selectedEdge = { layer: 0, input: 0, output: 0 };
            this.getDatasetForModel();
            this.updateModelInfo();

            // Plotly and the network graph measure their containers during render.
            document.getElementById('main-content').hidden = false;
            document.getElementById('visualization-mode').disabled = false;
            document.getElementById('loading-overlay').hidden = true;
            this.switchMode();
        } catch (error) {
            if (request !== this.requestId) return;
            this.showLoading(`Could not load ${name}. ${error.message}`);
        }
    }

    showLoading(error = '') {
        this.currentModel = null;
        this.currentModelName = null;
        this.stopAnimation();
        document.getElementById('main-content').hidden = true;
        document.getElementById('visualization-mode').disabled = true;
        const status = document.getElementById('loading-overlay');
        status.hidden = false;
        status.querySelector('.spinner').hidden = Boolean(error);
        status.querySelector('p').textContent = error || 'Loading trained model…';
        status.querySelector('button').hidden = !error;
    }

    updateModelInfo() {
        const info = this.currentModel.metadata;
        const infoText = `${info.num_layers} layers | ${info.total_parameters} parameters | Gaussian RBF | ${info.grid_size} intervals / ${info.grid_size + 1} centers`;
        document.getElementById('network-info').textContent = infoText;
    }
    
    stopAnimation() {
        this.networkViz.stopAnimation();
        this.inferenceEngine.stopAnimation();
        this.isAnimating = false;
        this.updateAnimationControl();
    }

    switchMode() {
        this.stopAnimation();
        this.updateGuide();
        // hide all panels
        document.querySelectorAll('.panel').forEach(panel => {
            panel.classList.remove('active');
        });
        
        // show current panel
        const panel = document.getElementById(`${this.currentMode}-panel`);
        if (panel) {
            panel.classList.add('active');
        }
        
        // initialize appropriate visualization
        switch (this.currentMode) {
            case 'network':
                this.networkViz.render(this.currentModel, this.selectedEdge);
                break;
            case 'splines':
                this.splineViz.render(this.currentModel, this.selectedEdge);
                break;
            case 'inference':
                this.inferenceEngine.render(this.currentModel, this.getDatasetForModel());
                break;
            case 'training':
                this.trainingViz.render(this.currentModel);
                break;
        }
    }
    
    getDatasetForModel() {
        const targetId = this.currentModel.metadata.target_id;
        const dataset = this.datasets && this.datasets[targetId];
        if (!dataset || dataset.target_id !== targetId) {
            throw new Error(`No matching dataset for target_id: ${targetId}`);
        }
        return dataset;
    }

    updateGuide() {
        const explanations = {
            network: 'Select an edge to see its learned curve. Thicker lines indicate larger sampled edge RMS, not feature importance.',
            splines: 'Click a curve or center to inspect the base activation plus Gaussian RBF contribution. In the shaded regions, only the Gaussian input is clamped.',
            inference: 'Move a slider to compare the prediction with the target. The labels show actual activations at this input.',
            training: 'The recorded training loss appears beside its relative decrease over a rolling window, so a negative decrease means the loss rose.'
        };
        document.getElementById('view-explanation').textContent = explanations[this.currentMode];
        document.querySelectorAll('.guide-steps button').forEach(button => {
            if (button.dataset.view === this.currentMode) button.setAttribute('aria-current', 'step');
            else button.removeAttribute('aria-current');
        });
    }

    updateAnimationControl() {
        const button = document.getElementById('play-button');
        button.hidden = !['network', 'inference'].includes(this.currentMode);
        button.disabled = !this.currentModel || this.motionPreference.matches || button.hidden;
        button.setAttribute('aria-pressed', String(Boolean(this.isAnimating)));
        button.textContent = this.motionPreference.matches
            ? 'Reduced motion: use manual controls'
            : this.isAnimating ? 'Pause animation' : this.animationLabel();
    }

    animationLabel() {
        return this.currentMode === 'inference' ? 'Sweep inputs (real inference)' : 'Illustrate connectivity';
    }

    playAnimation() {
        if (this.motionPreference.matches || !['network', 'inference'].includes(this.currentMode)) return;
        const visualization = this.currentMode === 'network' ? this.networkViz : this.inferenceEngine;
        this.isAnimating = !this.isAnimating;
        this.updateAnimationControl();
        if (this.isAnimating) visualization.startAnimation();
        else visualization.stopAnimation();
    }
}

// initialize app when page loads
document.addEventListener('DOMContentLoaded', () => {
    window.kanApp = new KANVisualizer();
});