'use strict';

// The file viewer and the CLI run the same study on the exported weights.
function runStudy(model, { forward, edgeProbe, targetValue }, sha256) {
    const { architecture, target_id } = model.metadata;
    if (target_id !== '2d_gaussian' || architecture.join(',') !== '2,15,1') {
        throw new Error('Choose the 2 → 15 → 1 Gaussian wave export (web/data/model_2d.json).');
    }
    const width = architecture[1];
    const readout = Array.from({ length: width }, (_, j) => edgeProbe(model.layers[1], j, 0));
    const limits = { reference: 0.20, treatment: 0.25, extraLeakage: 0.05 };
    const seed = 1729;
    let state = seed;
    function draw() {
        state = (Math.imul(1664525, state) + 1013904223) >>> 0;
        return 0.5 + (1.4 * state) / 2 ** 32;
    }

    function effect(terms, ids) {
        let sum = 0;
        for (const j of ids) sum += terms[j];
        return sum;
    }
    function checkChange(actual, expected) {
        if (!(Math.abs(actual - expected) < 1e-12)) throw new Error('Inconsistent branch substitution');
    }
    function observation(x, from, to, patches) {
        const a = forward(model, [x, from]);
        const b = forward(model, [x, to]);
        const terms = b.edges[1][0].map((value, j) => value - a.edges[1][0][j]);
        // Sum in index order throughout, including for the full-set reference.
        const full = terms.reduce((sum, value) => sum + value, 0);
        checkChange(full, b.output[0] - a.output[0]);
        for (const ids of patches) {
            // Independently swap only the y edge, then re-evaluate the nonlinear readout.
            let patched = 0;
            for (let j = 0; j < width; j++) {
                const donor = ids.includes(j) ? b : a;
                patched += readout[j](a.edges[0][j][0] + donor.edges[0][j][1]).total;
            }
            checkChange(patched - a.output[0], effect(terms, ids));
        }
        const exact = targetValue(target_id, [x, to]) - targetValue(target_id, [x, from]);
        return { full, terms, exact };
    }
    const rms = (rows, f) => Math.sqrt(rows.reduce((sum, row) => sum + f(row) ** 2, 0) / rows.length);
    function reference(rows) {
        const signalRMS = rms(rows, r => r.signal.full);
        if (!(signalRMS > 0)) throw new Error('Cannot normalize by a zero treatment response');
        const fullErrorVsLaw = rms(rows, r => r.signal.full - r.signal.exact) / signalRMS;
        const fullNull = rms(rows, r => r.null.full) / signalRMS;
        return {
            pairs: rows.length / 2, signalRMS, fullErrorVsLaw, fullNull,
            referencePass: fullErrorVsLaw <= limits.reference && fullNull <= limits.reference,
            leakageLimit: fullNull + limits.extraLeakage,
        };
    }
    function sample(pairs, patches = []) {
        const rows = [];
        for (let i = 0; i < pairs; i++) {
            const magnitude = draw();
            const t = draw();
            for (const x of [magnitude, -magnitude]) {
                const signal = observation(x, 0, t, patches);
                const control = observation(x, -t / 2, t / 2, patches);
                if (control.exact !== 0) throw new Error('Sign flip changed the target');
                rows.push({ x, t, signal, null: control });
            }
        }
        return rows;
    }

    const discovery = sample(64);
    const baseline = reference(discovery);
    const frontier = Array.from({ length: width + 1 }, (_, size) => ({
        size, total: 0, treatmentPassing: 0, passing: 0, best: null, bestPassing: null,
    }));
    const triples = [];
    const discoveryErrors = [];
    // Visit each increasing index list once. Reuse the parent sums without ever
    // subtracting from a running total (which would accumulate round-off).
    const signal = frontier.map(() => new Float64Array(discovery.length));
    const control = frontier.map(() => new Float64Array(discovery.length));
    const ids = [];
    function visit(start) {
        const size = ids.length;
        const level = frontier[size];
        const a = signal[size];
        const b = control[size];
        let residual = 0, leakage = 0;
        for (let r = 0; r < discovery.length; r++) {
            residual += (a[r] - discovery[r].signal.full) ** 2;
            leakage += b[r] ** 2;
        }
        const error = Math.sqrt(residual / discovery.length) / baseline.signalRMS;
        const leak = Math.sqrt(leakage / discovery.length) / baseline.signalRMS;
        level.total++;
        if (size === 3) {
            triples.push(ids.slice());
            discoveryErrors.push(error);
        }
        // The original triple search ranks by treatment only, never by sign leakage.
        if (!level.best || error < level.best.error) level.best = { ids: ids.slice(), error, leak };
        if (error <= limits.treatment) {
            level.treatmentPassing++;
            if (leak <= baseline.leakageLimit) {
                level.passing++;
                if (!level.bestPassing || error < level.bestPassing.error) {
                    level.bestPassing = { ids: ids.slice(), error, leak };
                }
            }
        }
        for (let j = start; j < width; j++) {
            for (let r = 0; r < discovery.length; r++) {
                signal[size + 1][r] = a[r] + discovery[r].signal.terms[j];
                control[size + 1][r] = b[r] + discovery[r].null.terms[j];
            }
            ids.push(j);
            visit(j + 1);
            ids.pop();
        }
    }
    visit(0);
    const selected = frontier[3].best.ids;
    // Historically the size search followed inspection of the triple's test result.
    // Both choices now freeze before generating test inputs; the extension is still exploratory.
    const minimal = frontier.find(level => level.passing).bestPassing.ids;
    const test = sample(256, [selected, minimal]);
    function error(rows, ids) {
        return rms(rows, r => effect(r.signal.terms, ids) - r.signal.full);
    }
    function leak(rows, ids) {
        return rms(rows, r => effect(r.null.terms, ids));
    }
    function score(rows, ref = reference(rows), errors = triples.map(ids => error(rows, ids) / ref.signalRMS)) {
        // Re-ranking on test or within a stratum is descriptive only.
        errors.sort((a, b) => a - b);
        return {
            ...ref,
            tripleErrorVsFull: error(rows, selected) / ref.signalRMS,
            tripleNull: leak(rows, selected) / ref.signalRMS,
            medianTripleError: errors[Math.floor(errors.length / 2)],
            oracleLowerBoundOnTripleError: errors[0],
        };
    }
    const held = score(test);
    const wider = {
        ids: minimal,
        testError: error(test, minimal) / held.signalRMS,
        testLeakage: leak(test, minimal) / held.signalRMS,
    };
    const result = {
        sha256, seed, limits,
        searched: triples.length,
        selectedZeroBased: selected,
        exploratory: { searched: frontier.reduce((sum, level) => sum + level.total, 0), wider, frontier },
        discovery: score(discovery, baseline, discoveryErrors),
        test: held,
        upToOne: score(test.filter(r => r.t <= 1)),
        aboveOne: score(test.filter(r => r.t > 1)),
        passesAccuracyAndLeakage: held.referencePass && held.tripleErrorVsFull <= limits.treatment &&
            held.tripleNull <= held.leakageLimit,
    };
    return { result, discovery, test };
}

if (typeof module === 'object' && module.exports) module.exports = runStudy;
