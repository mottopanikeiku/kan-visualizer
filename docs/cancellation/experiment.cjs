'use strict';

const { readFileSync } = require('node:fs');
const { createHash } = require('node:crypto');
const evaluator = require('../../web/js/model-forward.js');
const runStudy = require('./study.js');

const bytes = readFileSync(`${__dirname}/../../web/data/model_2d.json`);
const data = runStudy(JSON.parse(bytes), evaluator, createHash('sha256').update(bytes).digest('hex'));

if (process.argv.includes('--html')) {
    // The portable copy needs neither the checkpoint picker nor the local scripts.
    const template = readFileSync(`${__dirname}/viewer.html`, 'utf8');
    const record = `<script type="application/json" id="record">${JSON.stringify(data)}</script>`;
    const html = template.replace(/<!-- load model -->[\s\S]*?<!-- end model -->/, record);
    if (html === template) throw new Error('Missing model block in viewer.html');
    console.log(html);
} else {
    console.log(JSON.stringify(data.result, null, 2));
}
