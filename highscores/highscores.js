'use strict';

const $ = id => document.getElementById(id);
const VARIANTS = ['maxi', 'yatzy', 'yahtzee'];
const initialHash = location.hash.slice(1);
let activeVariant = VARIANTS.includes(initialHash) ? initialHash : 'maxi';
let data = null;

function apiBase() {
    if (location.hostname === 'localhost' || location.hostname === '127.0.0.1') return '';
    return typeof SOLVER_HOST !== 'undefined' ? SOLVER_HOST : '';
}

function formatDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
    return d.toISOString().slice(0, 10);
}

function render() {
    document.querySelectorAll('.tab').forEach(tab => {
        const selected = tab.dataset.variant === activeVariant;
        tab.classList.toggle('active', selected);
        tab.setAttribute('aria-selected', String(selected));
    });
    if (!data) return;
    const list = data[activeVariant] || [];
    if (!list.length) {
        $('board').hidden = true;
        $('status').hidden = false;
        $('status').className = 'status';
        $('status').textContent = 'No scores recorded for this variant yet. Be the first!';
        return;
    }
    $('status').hidden = true;
    $('board').hidden = false;
    const rows = list.map((entry, idx) => {
        const tr = document.createElement('tr');
        const cells = [
            ['rank', String(idx + 1)],
            ['name', entry.name],
            ['score', String(entry.score)],
            ['players', entry.players === 1 ? 'Solo' : `${entry.players}p`],
            ['date', formatDate(entry.date)]
        ];
        for (const [cls, text] of cells) {
            const td = document.createElement('td');
            td.className = cls;
            td.textContent = text;
            tr.append(td);
        }
        return tr;
    });
    $('rows').replaceChildren(...rows);
}

document.querySelectorAll('.tab').forEach(tab => {
    tab.onclick = () => {
        activeVariant = tab.dataset.variant;
        history.replaceState(null, '', `#${activeVariant}`);
        render();
    };
});

async function load() {
    render();
    try {
        const res = await fetch(`${apiBase()}/api/highscores`);
        if (!res.ok) throw new Error(`Server returned ${res.status}`);
        data = await res.json();
        render();
    } catch (err) {
        $('board').hidden = true;
        $('status').hidden = false;
        $('status').className = 'status error';
        $('status').textContent = 'Could not load highscores right now. Please try again later.';
    }
}

load();
