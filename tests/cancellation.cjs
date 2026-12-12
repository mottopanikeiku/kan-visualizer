'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const runStudy = require('../docs/cancellation/study.js');
const evaluator = require('../web/js/model-forward.js');
const model = require('../web/data/model_2d.json');
const { result, discovery, test: holdout } = runStudy(model, evaluator);
const { frontier, wider } = result.exploratory;
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);

test('matched moves, opposite x signs and disjoint pairs; sign control has zero target change', () => {
    const seen = new Set();
    for (const rows of [discovery, holdout]) {
        for (let i = 0; i < rows.length; i += 2) {
            const { x, t } = rows[i];
            assert.equal(rows[i + 1].x, -x);
            assert.equal(rows[i + 1].t, t);
            assert.ok(!seen.has(`${x},${t}`));
            seen.add(`${x},${t}`);
        }
        for (const row of rows) {
            const { x, t } = row;
            const output = y => evaluator.forward(model, [x, y]).output[0];
            close(row.signal.full, output(t) - output(0));
            close(row.null.full, output(t / 2) - output(-t / 2));
            close(row.signal.exact, Math.sin(x) * (Math.exp(-t * t) - 1));
            close(row.null.exact, 0);
        }
    }
});

test('patching none makes no change; patching all recovers the imperfect network, not the law', () => {
    const empty = frontier[0];
    const full = frontier.at(-1);
    assert.deepEqual(empty.best, { ids: [], error: 1, leak: 0 });
    assert.equal(empty.passing, 0);
    assert.equal(full.best.error, 0);
    assert.equal(full.best.leak, result.discovery.fullNull);
    assert.ok(full.best.leak > 0);
    assert.equal(full.passing, 1);
});

test('independent mask enumeration reproduces discovery counts and both selection rules', () => {
    // Build all masks one observation at a time, independently of the prefix search.
    const n = 1 << 15;
    const signal = new Float64Array(n), flip = new Float64Array(n);
    const residual = new Float64Array(n), leakage = new Float64Array(n);
    for (const row of discovery) {
        residual[0] += row.signal.full ** 2;
        for (let mask = 1; mask < n; mask++) {
            const prev = mask & (mask - 1);
            const index = 31 - Math.clz32(mask ^ prev);
            signal[mask] = signal[prev] + row.signal.terms[index];
            flip[mask] = flip[prev] + row.null.terms[index];
            residual[mask] += (signal[mask] - row.signal.full) ** 2;
            leakage[mask] += flip[mask] ** 2;
        }
    }
    const counts = Array.from({ length: 16 }, () => ({ total: 0, treatment: 0, both: 0 }));
    const cap = Math.sqrt(leakage[n - 1] / residual[0]) + 0.05;
    const maskOf = ids => ids.reduce((mask, j) => mask | (1 << j), 0);
    for (let mask = 0; mask < n; mask++) {
        let size = 0;
        for (let bits = mask; bits; bits &= bits - 1) size++;
        const group = counts[size];
        group.total++;
        if (group.best === undefined || residual[mask] < residual[group.best]) group.best = mask;
        if (Math.sqrt(residual[mask] / residual[0]) > 0.25) continue;
        group.treatment++;
        if (Math.sqrt(leakage[mask] / residual[0]) > cap) continue;
        group.both++;
        if (group.joint === undefined || residual[mask] < residual[group.joint]) group.joint = mask;
    }
    assert.equal(result.searched, 455);
    assert.equal(result.exploratory.searched, n);
    for (const [size, group] of counts.entries()) {
        const level = frontier[size];
        assert.deepEqual([level.total, level.treatmentPassing, level.passing], [group.total, group.treatment, group.both]);
        assert.equal(maskOf(level.best.ids), group.best);
        if (group.both) assert.equal(maskOf(level.bestPassing.ids), group.joint);
        else assert.equal(level.bestPassing, null);
    }
    assert.equal(maskOf(result.selectedZeroBased), counts[3].best);
    assert.equal(maskOf(wider.ids), counts.find(group => group.both).joint);
});

test('test uses the frozen discovery sets and its own full-treatment denominator', () => {
    const rms = f => Math.hypot(...holdout.map(f)) / Math.sqrt(holdout.length);
    const scale = rms(row => row.signal.full);
    const sum = (terms, ids) => ids.reduce((value, id) => value + terms[id], 0);
    close(result.test.signalRMS, scale);
    close(result.test.leakageLimit, rms(row => row.null.full) / scale + 0.05);
    for (const [ids, error, leak] of [
        [result.selectedZeroBased, result.test.tripleErrorVsFull, result.test.tripleNull],
        [wider.ids, wider.testError, wider.testLeakage],
    ]) {
        close(error, rms(row => row.signal.full - sum(row.signal.terms, ids)) / scale);
        close(leak, rms(row => sum(row.null.terms, ids)) / scale);
    }
});
