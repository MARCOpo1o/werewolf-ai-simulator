/* Pixel-art village for the live game view.
 *
 * Everything is drawn by this file on a small canvas (one canvas pixel = one
 * art pixel) that CSS scales up. All art is original; no tileset is used.
 * The sprites and room match Figure 1 of the Agent Audits paper.
 *
 * Public API: PixelScene.{init, update, act, layout, portrait}
 */
const PixelScene = (() => {
    const INK = '#33283a';

    // ------------------------------------------------------------ sprites, 16 x 20
    const PERSON = [
        '................', '.....hhhhhh.....', '...hhhhhhhhhh...', '..hhjjhhhhhhhh..',
        '..hjjhhhhhhhhh..', '..hhhhhhhhhhhh..', '..hhsshsshsshh..', '..hssssssssssh..',
        '..hssessssessh..', '..hssessssessh..', '...snssssssns...', '....ssssssss....',
        '.....cccccc.....', '...sccccccccs...', '...scCccccCcs...', '....cCbbbbCc....',
        '....cccccccc....', '....pppppppp....', '....ppp..ppp....', '....ooo..ooo....',
    ];
    const WOLF = [
        '..gg........gg..', '..gig......gig..', '..giggggggggig..', '..gjjggggggggg..',
        '..gjgggggggggg..', '..gggggggggggg..', '..gkkggggggkkg..', '..ggyyggggyygg..',
        '..ggkyggggykgg..', '..gggwwwwwwggg..', '...gwwwkkwwwg...', '....wwkwwkww....',
        '.....cccccc.....', '...gccccccccg...', '...gcCccccCcg...', '...gcCbbbbCcg...',
        '....cccccccc....', '....pppppppp....', '....ppp..ppp....', '....ggg..ggg....',
    ];
    const H12 = '..hhhhhhhhhhhh..';
    const PERSON_BACK = { 6: H12, 7: H12, 8: H12, 9: H12, 10: '...hhhhhhhhhh...', 11: '....hhhhhhhh....' };
    const G12 = '..gggggggggggg..';
    const WOLF_BACK = { 1: '..ggg......ggg..', 2: G12, 6: G12, 7: G12, 8: G12, 9: G12, 10: '...gggggggggg...', 11: '....gggggggg....' };
    const STYLES = [
        { 10: '...hhsssssshh...', 11: '....hhmmmmhh....', 12: '.....chhhhc.....' },               // beard
        { 0: '.....tttttt.....', 1: '....tttttttt....', 2: '....tttttttt....', 3: '....rrrrrrrr....',
          4: '.tttttttttttttt.', 5: '..uuuuuuuuuuuu..' },                                            // straw hat
        { 0: '......hhhh......', 1: '.....hhhhhh.....', 10: '..hsnssssssnsh..', 11: '..h.ssssssss.h..' }, // bun
        {},                                                                                          // short hair
        { 0: '....h..hh..h....', 1: '...hhhhhhhhhh...' },                                            // spiky hair
        { 9: '..hhsesssseshh..', 10: '..hhnssssssnhh..', 11: '..hhsssssssshh..', 12: '..hh.cccccc.hh..' }, // long hair
    ];
    const HOOD = {
        0: '.....qqqqqq.....', 1: '...qqqqqqqqqq...', 2: '..qqqqqqqqqqqq..', 3: '..qqqqqyyqqqqq..',
        4: '..qqqqyyyyqqqq..', 5: '..qqQQQQQQQQqq..', 6: '..qqssssssssqq..', 7: '..qqssssssssqq..',
        8: '..qqsessssesqq..', 9: '..qqsessssesqq..', 10: '..qqnssssssnqq..', 11: '...qqssssssqq...',
    };
    const Q12 = '..qqqqqqqqqqqq..';
    const HOOD_BACK = { 3: Q12, 4: Q12, 5: Q12, 6: Q12, 7: Q12, 8: Q12, 9: Q12, 10: Q12, 11: '...qqqqqqqqqq...' };

    const BASE = { s: '#f8cfa6', n: '#f0a58c', e: '#2f2433', m: '#c0705c', o: '#4a342c', k: '#26202e', w: '#efeae6',
        y: '#ffd23e', i: '#e59aa6', t: '#efc968', u: '#c99b45', r: '#c2503c', q: '#5b4a8c', Q: '#41346a' };
    const SKINS = ['#f8cfa6', '#e3ac7c', '#f6d8ba', '#b97b52', '#f8cfa6', '#8d5a3b', '#f0c096'];
    const HAIR = [['#7a4a30', '#9c6545'], ['#5a3b2a', '#76503a'], ['#b9bccb', '#dcdfe9'], ['#33344a', '#565873'],
        ['#f0be3a', '#ffe07a'], ['#a5452f', '#c9674a'], ['#26222e', '#453f52']];
    const SHIRTS = [['#e08a3c', '#b86c2a'], ['#5fa85a', '#478545'], ['#a86cc0', '#864f9d'], ['#4f97c4', '#3a769d'],
        ['#2fae74', '#218a59'], ['#d9c04a', '#b39a30'], ['#d9708f', '#b35271'], ['#7f8aa3', '#626c84']];
    const FUR = [['#7d7f98', '#9c9eb6', '#b23a48', '#8a2a38'], ['#a47a5a', '#c39a76', '#3f7f6d', '#2f6253'],
        ['#5a5566', '#7a7488', '#c07a2e', '#935a1e'], ['#c9b7a2', '#e2d4c3', '#46508f', '#343c70'],
        ['#8a4b3a', '#ab6853', '#5d6b3a', '#46512a']];

    const patch = (rows, changes) => rows.map((row, i) => changes[i] || row);
    const spriteCache = new Map();

    /** Sprite canvas (18 x 22, with a one-pixel outline) for a player. */
    function sprite(id, role, { back = false, asleep = false } = {}) {
        const key = `${id}|${role}|${back}|${asleep}`;
        if (spriteCache.has(key)) return spriteCache.get(key);
        let rows;
        const pal = { ...BASE };
        if (role === 'werewolf') {
            rows = back ? patch(WOLF, WOLF_BACK) : WOLF;
            const [g, j, c, C] = FUR[id % FUR.length];
            Object.assign(pal, { g, j, c, C, b: '#3a2226', p: '#47466a' });
        } else if (role === 'seer') {
            rows = patch(PERSON, HOOD);
            if (back) rows = patch(rows, HOOD_BACK);
            Object.assign(pal, { c: '#6f5ba8', C: '#54438a', b: '#e6bd55', p: '#38324e' });
        } else if (role === 'unknown') {
            rows = patch(PERSON, HOOD);
            if (back) rows = patch(rows, HOOD_BACK);
            Object.assign(pal, { q: '#646875', Q: '#50535f', y: '#777b8a', c: '#747887',
                C: '#5a5e69', b: '#444753', p: '#383b46' });
        } else {
            rows = patch(PERSON, STYLES[id % STYLES.length]);
            if (back) rows = patch(rows, PERSON_BACK);
            const [h, j] = HAIR[id % HAIR.length];
            const [c, C] = SHIRTS[id % SHIRTS.length];
            Object.assign(pal, { h, j, c, C, s: SKINS[id % SKINS.length], b: '#5a3a22', p: id % 2 ? '#7a5b42' : '#4a4e72' });
        }
        if (asleep && !back) rows = patch(rows, { 8: rows[8].replace(/e/g, 's') });
        const cv = document.createElement('canvas');
        cv.width = 18; cv.height = 22;
        const g2 = cv.getContext('2d');
        const filled = (x, y) => y >= 0 && y < 20 && x >= 0 && x < 16 && rows[y][x] !== '.';
        for (let y = -1; y <= 20; y++) {
            for (let x = -1; x <= 16; x++) {
                if (filled(x, y)) g2.fillStyle = pal[rows[y][x]] || '#ff00ff';
                else if (filled(x - 1, y) || filled(x + 1, y) || filled(x, y - 1) || filled(x, y + 1)) g2.fillStyle = INK;
                else continue;
                g2.fillRect(x + 1, y + 1, 1, 1);
            }
        }
        spriteCache.set(key, cv);
        return cv;
    }

    // ------------------------------------------------------------ scene state
    const ROOM_W = 190, ROOM_H = 152, WALL = 24, MARGIN = 7;
    let canvas, ctx, stage, onLayout;
    let W = 0, H = 0, scale = 3, rx = 0, ry = 0;
    let bgDay = null, bgNight = null;
    let players = [], dead = new Set(), phase = 'setup', winner = null;
    let action = null, frame = 0;
    const still = window.matchMedia('(prefers-reduced-motion: reduce)');

    const isNight = () => !winner && phase.startsWith('night');

    function rng(seed) {
        let a = seed >>> 0;
        return () => {
            a = (a + 0x6d2b79f5) | 0;
            let t = Math.imul(a ^ (a >>> 15), 1 | a);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
    }

    function painter(g) {
        const rect = (x, y, w, h, c) => { g.fillStyle = c; g.fillRect(x, y, w, h); };
        const box = (x, y, w, h, c, edge = INK) => { rect(x, y, w, h, edge); rect(x + 1, y + 1, w - 2, h - 2, c); };
        return { rect, box, put: (x, y, c) => rect(x, y, 1, 1, c) };
    }

    /** Seat angle. Large groups are spaced by distance along the ellipse, so
     *  neighbours at the narrow ends of the table do not hide each other. */
    function seatAngle(i, n, a, b) {
        const top = -Math.PI / 2;
        if (n <= 9) return top + (2 * Math.PI * i) / n;
        const steps = 720, lengths = [0];
        for (let k = 1; k <= steps; k++) {
            const t = top + (2 * Math.PI * (k - 0.5)) / steps;
            lengths.push(lengths[k - 1] + Math.hypot(a * Math.sin(t), b * Math.cos(t)));
        }
        const k = lengths.findIndex(length => length >= (lengths[steps] * i) / n);
        return top + (2 * Math.PI * k) / steps;
    }

    /** Feet position of seat i of n, clockwise from the top of the table. */
    function seat(i, n) {
        const [a, b] = n > 9 ? [80, 42] : [74, 36];
        const t = seatAngle(i, n, a, b);
        const s = Math.sin(t);
        return {
            x: Math.round(rx + ROOM_W / 2 + a * Math.cos(t)),
            y: Math.round(ry + WALL + 68 + b * s + (s > 0.3 ? 9 : 0)),
            back: s > 0.45,
            below: s > 0.45,
        };
    }

    // ------------------------------------------------------------ static background
    function paintBackground(night) {
        const cv = document.createElement('canvas');
        cv.width = W; cv.height = H;
        const g = cv.getContext('2d');
        const { rect, box, put } = painter(g);
        const rnd = rng(7);
        const pick = list => list[Math.floor(rnd() * list.length)];
        const inRoom = (x, y, pad) => x > rx - pad && x < rx + ROOM_W + pad && y > ry - pad && y < ry + ROOM_H + pad;

        rect(0, 0, W, H, '#93ee7c');
        for (let i = 0; i < (W * H) / 500; i++) {
            const x = Math.floor(rnd() * W), y = Math.floor(rnd() * H);
            for (const [a, b] of [[0, 0], [1, -1], [2, 0], [-1, -1]]) put(x + a, y + b, '#62c45c');
        }
        const doorY = ry + ROOM_H - 26;
        for (let y = doorY; y < doorY + 13; y++) {
            for (let x = 0; x < rx; x++) {
                if (y >= doorY + 1 + (x % 7 === 0) && y <= doorY + 11 - (x % 5 === 0)) put(x, y, rnd() < 0.14 ? '#dcc588' : '#ecd9a0');
            }
        }
        for (let i = 0; i < (W * H) / 1800; i++) {
            const x = Math.floor(rnd() * W), y = Math.floor(rnd() * H);
            const c = pick(['#f0566a', '#b05be0', '#ffb02e']);
            if (inRoom(x, y, 8) || (x < rx && Math.abs(y - doorY - 6) < 11)) continue;
            put(x, y - 1, c); put(x - 1, y, c); put(x + 1, y, c);
            put(x, y, '#fff3b0'); put(x, y + 1, '#3f8f4a'); put(x, y + 2, '#3f8f4a');
        }

        const tree = (cx, by) => {
            rect(cx - 2, by - 6, 5, 6, '#c9673a'); rect(cx - 2, by - 6, 1, 6, INK); rect(cx + 2, by - 6, 1, 6, INK);
            rect(cx - 3, by, 7, 1, '#5aa84f');
            for (let y = -22; y < -3; y++) {
                for (let x = -10; x <= 10; x++) {
                    const d = (x / 9.6) ** 2 + ((y + 12.5) / 9.3) ** 2;
                    if (d > 1) continue;
                    const lit = -x * 0.6 - (y + 12.5) + (Math.abs(x + y) % 2) * 2;
                    put(cx + x, by + y, d > 0.84 ? '#2b5f63' : lit > 7 ? '#86d08a' : lit > 0 ? '#57b078' : '#3f8d70');
                }
            }
        };
        const trees = [];
        for (let tries = 0; tries < 900 && trees.length < (W * H) / 900; tries++) {
            const x = Math.floor(rnd() * (W + 10)) - 5, y = Math.floor(rnd() * (H + 20)) + 4;
            if (x > rx - 18 && x < rx + ROOM_W + 18 && y > ry - 6 && y < ry + ROOM_H + 28) continue;
            if (x < rx && y > doorY - 3 && y < doorY + 36) continue;
            if (trees.some(([a, b]) => Math.abs(a - x) < 17 && Math.abs(b - y) < 15)) continue;
            trees.push([x, y]);
        }
        trees.sort((a, b) => a[1] - b[1]).forEach(([x, y]) => tree(x, y));

        // ---- the hall, seen from above with the roof off
        rect(rx - 4, ry - 4, ROOM_W + 8, ROOM_H + 8, INK);
        rect(rx - 3, ry - 3, ROOM_W + 6, ROOM_H + 6, '#fbfaf6');
        rect(rx - 1, ry - 1, ROOM_W + 2, ROOM_H + 2, INK);
        rect(rx, ry, ROOM_W, WALL, '#d9cbb2');
        rect(rx, ry + WALL - 3, ROOM_W, 3, '#9c8f86');
        for (let b = 0; b < ROOM_H - WALL; b++) {
            for (let a = 0; a < ROOM_W; a++) {
                const r = Math.floor(b / 6);
                put(rx + a, ry + WALL + b, b % 6 === 5 || (a + r * 17) % 40 === 0 ? '#c08347' : r % 2 ? '#dfa564' : '#e5ae6e');
            }
        }
        rect(rx - 4, doorY + 1, 5, 11, '#dfa564'); rect(rx - 4, doorY, 5, 1, INK); rect(rx - 4, doorY + 12, 5, 1, INK);

        const windowAt = (x, y) => {
            box(x, y, 15, 12, night ? '#262a5e' : '#8fd0f0');
            if (night) { put(x + 3, y + 3, '#fff6c9'); put(x + 10, y + 7, '#fff6c9'); put(x + 12, y + 3, '#c9d2ff'); } else {
                rect(x + 2, y + 2, 2, 4, '#e4f6ff'); rect(x + 9, y + 2, 2, 4, '#e4f6ff');
            }
            rect(x + 7, y, 1, 12, INK);
        };
        const shelf = (x, y, w) => {
            box(x, y, w, 21, '#8a5433');
            for (const r of [2, 8, 14]) {
                rect(x + 2, y + r, w - 4, 4, '#5e3722');
                for (let a = x + 2; a < x + w - 2; a += 2) {
                    rect(a, y + r + (rnd() < 0.5 ? 1 : 0), 1, 3, pick(['#e05a4e', '#4f97c4', '#f0c04a', '#6fbf73', '#c58be0']));
                }
                rect(x + 1, y + r + 4, w - 2, 1, '#a96b43');
            }
        };
        const mid = rx + ROOM_W / 2;
        windowAt(rx + 7, ry + 5); shelf(rx + 28, ry + 5, 26); windowAt(rx + 60, ry + 5);
        windowAt(mid + 21, ry + 5); shelf(rx + ROOM_W - 26, ry + 5, 22);
        // wolf-moon banner
        box(mid - 9, ry + 2, 19, 18, '#3b3260');
        for (let a = -6; a <= 6; a++) for (let b = -6; b <= 6; b++) if (a * a + b * b <= 37) put(mid + a, ry + 11 + b, '#ffe9a3');
        ['x...x', 'xx.xx', 'xxxxx', 'x.x.x', '.xxx.', '..x..'].forEach((row, b) => [...row].forEach((ch, a) => {
            if (ch === 'x') put(mid - 2 + a, ry + 8 + b, '#3b3260');
        }));
        // fireplace (the fire itself is animated)
        box(fire().x - 10, ry + 3, 22, 22, '#a9a3ae'); box(fire().x - 6, ry + 10, 14, 15, '#3a2a2e');

        // rug
        const cx = mid, cy = ry + WALL + 66;
        for (let y = -42; y <= 42; y++) {
            for (let x = -86; x <= 86; x++) {
                const d = (x / 86.4) ** 2 + (y / 42.4) ** 2;
                if (d <= 1) put(cx + x, cy + y, d > 0.93 ? '#b9465a' : d > 0.87 ? '#f0d9a0' : '#cf5f6c');
            }
        }
        return cv;
    }

    const fire = () => ({ x: rx + ROOM_W - 45, y: ry + 24 });

    // ------------------------------------------------------------ moving parts
    function drawTable(p) {
        const x = rx + ROOM_W / 2, y = ry + WALL + 64;
        for (const [dy, base] of [[5, '#7d4a2b'], [0, '#c98249']]) {
            for (let b = -17; b <= 17; b++) {
                for (let a = -38; a <= 38; a++) {
                    const d = (a / 38.4) ** 2 + (b / 17.4) ** 2;
                    if (d <= 1) p.put(x + a, y + b + dy, d > 0.94 ? INK : dy === 0 && d < 0.66 && b % 5 ? '#e0a068' : base);
                }
            }
        }
        if (phase === 'day_vote') {
            p.box(x - 9, y - 9, 19, 15, '#5b8fd0'); p.rect(x - 8, y - 8, 17, 3, '#86b4ea');
            p.rect(x - 4, y - 7, 9, 1, INK);
            const drop = action?.type === 'vote' ? Math.min(4, (frame - action.start)) : 0;
            p.box(x - 3, y - 14 + drop, 7, 8 - drop, '#ffffff');
            for (const [a, b] of [[-24, -3], [18, -5], [-20, 5], [21, 4]]) p.box(x + a, y + b, 7, 5, '#ffffff');
        } else {
            p.box(x - 3, y - 4, 7, 5, '#e6bd55'); p.rect(x - 1, y - 11, 3, 8, '#fffdf0');
            p.rect(x - 1, y - 14 - (frame % 4 < 2 ? 1 : 0), 2, 3, '#ff9b3d'); p.put(x, y - 13, '#ffe27a');
            for (const [a, b, c] of [[-23, -2, '#c2503c'], [18, -4, '#4f97c4'], [-10, 8, '#5fa85a'], [12, 8, '#efc968']]) {
                p.box(x + a, y + b, 6, 6, c); p.rect(x + a + 1, y + b + 1, 4, 1, '#6b3f26'); p.put(x + a + 6, y + b + 2, INK); p.put(x + a + 6, y + b + 3, INK);
            }
        }
    }

    function drawGrave(p, x, y) {
        p.rect(x - 6, y - 13, 13, 13, INK); p.rect(x - 5, y - 14, 11, 1, INK);
        p.rect(x - 5, y - 13, 11, 12, '#b9b5c2'); p.rect(x - 4, y - 12, 2, 10, '#dedbe5');
        p.rect(x, y - 11, 1, 7, '#6f6a7c'); p.rect(x - 2, y - 9, 5, 1, '#6f6a7c');
        p.rect(x - 7, y - 1, 15, 2, '#5aa84f'); p.put(x - 5, y - 2, '#5aa84f'); p.put(x + 5, y - 2, '#5aa84f');
    }

    function bubble(p, x, y, kind) {
        const w = 17, h = 11;
        const left = x - 8, top = y - h - 3;
        const face = kind === 'whisper' ? '#ffd9de' : '#ffffff';
        p.rect(left + 1, top, w - 2, h, INK); p.rect(left, top + 1, w, h - 2, INK);
        p.rect(left + 1, top + 1, w - 2, h - 2, face);
        if (kind === 'thought') { p.box(x - 1, y - 3, 4, 3, face); p.put(x, y + 1, INK); } else {
            p.rect(x - 1, y - 4, 3, 2, face); p.put(x - 2, y - 3, INK); p.put(x + 2, y - 3, INK); p.rect(x - 1, y - 2, 3, 1, INK);
        }
        const n = still.matches ? 3 : 1 + (Math.floor(frame / 2) % 3);
        for (let i = 0; i < n; i++) p.rect(left + 3 + i * 4, top + 4, 3, 3, kind === 'thought' ? '#a9a3b8' : kind === 'whisper' ? '#b3203a' : INK);
    }

    function trail(p, a, b, color) {
        const dx = b.x - a.x, dy = b.y - a.y;
        const steps = Math.max(1, Math.floor(Math.hypot(dx, dy) / 5));
        const shown = still.matches ? steps : Math.min(steps, (frame - action.start) * 3);
        for (let i = 2; i <= shown - 1; i++) {
            const x = Math.round(a.x + (dx * i) / steps), y = Math.round(a.y - 11 + (dy * i) / steps);
            p.rect(x - 1, y - 1, 4, 4, INK); p.rect(x, y, 2, 2, color);
        }
    }

    function crosshair(p, x, y, color) {
        const r = still.matches || frame % 4 < 2 ? 12 : 13;
        for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
            const cx = x + sx * r, cy = y - 11 + sy * r;
            for (const [c, o] of [[INK, 1], [color, 0]]) {
                p.rect(Math.min(cx, cx - sx * 5) - o, cy - o, 6 + 2 * o, 2 + 2 * o, c);
                p.rect(cx - o, Math.min(cy, cy - sy * 5) - o, 2 + 2 * o, 6 + 2 * o, c);
            }
        }
    }

    function draw() {
        if (!ctx || !W) return;
        const night = isNight();
        if (night && !bgNight) bgNight = paintBackground(true);
        if (!night && !bgDay) bgDay = paintBackground(false);
        ctx.drawImage(night ? bgNight : bgDay, 0, 0);
        const p = painter(ctx);
        const f = fire();
        const flick = frame % 4;
        p.rect(f.x - 3, f.y - 5, 8, 5, '#ff7a2f'); p.rect(f.x - 1 + (flick < 2 ? 0 : 1), f.y - 9, 3, 5, '#ff7a2f');
        p.rect(f.x - 1, f.y - 4 - (flick % 2), 4, 4, '#ffd24a');

        const seats = players.map((pl, i) => ({ ...seat(i, players.length), pl }));
        const spot = id => seats.find(s => s.pl.id === id);
        const things = seats.map(s => ({ y: s.y, run: () => {
            if (dead.has(s.pl.id)) return drawGrave(p, s.x, s.y);
            const busy = action && action.actor === s.pl.id;
            const asleep = night && s.pl.role === 'villager' && !busy;
            const cheer = winner && (winner === 'wolf') === (s.pl.role === 'werewolf');
            let hop = 0;
            if (!still.matches) {
                if (busy || cheer) hop = (frame + s.pl.id) % 4 < 2 ? 2 : 0;
                else if (!asleep) hop = (frame + s.pl.id * 3) % 14 < 2 ? 1 : 0;
            }
            ctx.fillStyle = 'rgba(51,40,58,.28)'; ctx.fillRect(s.x - 6, s.y - 1, 13, 3);
            ctx.drawImage(sprite(s.pl.id, s.pl.role, { back: s.back, asleep }), s.x - 9, s.y - 21 - hop);
        } }));
        things.push({ y: ry + WALL + 82, run: () => drawTable(p) });
        things.sort((a, b) => a.y - b.y).forEach(t => t.run());

        if (night) {
            ctx.globalCompositeOperation = 'multiply';
            ctx.fillStyle = '#5560b4';
            ctx.fillRect(0, 0, W, ry - 4); ctx.fillRect(0, ry + ROOM_H + 4, W, H);
            ctx.fillRect(0, ry - 4, rx - 4, ROOM_H + 8); ctx.fillRect(rx + ROOM_W + 4, ry - 4, W, ROOM_H + 8);
            ctx.fillStyle = '#9088cc';
            ctx.fillRect(rx - 4, ry - 4, ROOM_W + 8, ROOM_H + 8);
            ctx.globalCompositeOperation = 'lighter';
            const table = { x: rx + ROOM_W / 2, y: ry + WALL + 56 };
            for (const [cx, cy, r] of [[f.x, f.y, 38], [f.x, f.y, 28], [f.x, f.y, 18], [table.x, table.y, 48], [table.x, table.y, 34], [table.x, table.y, 20]]) {
                ctx.fillStyle = 'rgba(255,150,60,.09)';
                for (let y = -r; y <= r; y += 2) {
                    const w = Math.floor(Math.sqrt(r * r - y * y) / 2) * 2 + (flick < 2 ? 0 : 2);
                    const x0 = Math.max(rx, cx - w), x1 = Math.min(rx + ROOM_W, cx + w);
                    if (cy + y >= ry && cy + y < ry + ROOM_H) ctx.fillRect(x0, cy + y, x1 - x0, 2);
                }
            }
            ctx.globalCompositeOperation = 'source-over';
            const rnd = rng(31);
            for (let i = 0; i < (W * H) / 1500; i++) {
                const x = Math.floor(rnd() * W), y = Math.floor(rnd() * H), t = Math.floor(rnd() * 16);
                if (x > rx - 6 && x < rx + ROOM_W + 6 && y > ry - 6 && y < ry + ROOM_H + 6) continue;
                if ((frame + t) % 16 < 8) p.rect(x, y - ((frame + t) % 16 < 4 ? 1 : 0), 1, 1, '#fff27a');
            }
            seats.forEach(s => {
                if (dead.has(s.pl.id)) return;
                if (s.pl.role === 'werewolf' && !s.back) {
                    const y = s.y - 21 + 8;
                    p.rect(s.x - 4, y, 2, 1, '#ffe34d'); p.rect(s.x + 2, y, 2, 1, '#ffe34d');
                } else if (s.pl.role === 'villager') {
                    const up = Math.floor((frame + s.pl.id * 5) / 3) % 4;
                    const x = s.x + 8 + up, y = s.y - 18 - up * 2;
                    p.rect(x, y, 5, 1, '#ffffff'); p.rect(x, y + 4, 5, 1, '#ffffff');
                    for (let k = 1; k < 4; k++) p.put(x + 4 - k, y + k, '#ffffff');
                }
            });
        }

        if (action) {
            const a = spot(action.actor), b = spot(action.target);
            if (['message', 'whisper', 'thought'].includes(action.type) && a) {
                bubble(p, a.x + (a.x > rx + ROOM_W / 2 + 4 ? -20 : 20), a.y - 12, action.type === 'message' ? 'speech' : action.type);
            }
            if (action.type === 'vote' && a && b) trail(p, a, b, '#ffd23e');
            if (action.type === 'divine' && a && b) trail(p, a, b, '#c9a2ff');
            if (b && ['vote', 'kill', 'divine'].includes(action.type)) {
                crosshair(p, b.x, b.y, { vote: '#ffd23e', kill: '#f0384f', divine: '#c9a2ff' }[action.type]);
            }
        }
    }

    // ------------------------------------------------------------ public API
    function resize() {
        const box = stage.getBoundingClientRect();
        if (box.width < 10 || box.height < 10) return;
        const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));
        const fit = Math.min(box.width / (ROOM_W + 2 * MARGIN), box.height / (ROOM_H + 2 * MARGIN));
        scale = Math.max(1, Math.floor(fit * dpr) / dpr);
        W = Math.ceil(box.width / scale); H = Math.ceil(box.height / scale);
        canvas.width = W; canvas.height = H;
        canvas.style.width = `${W * scale}px`; canvas.style.height = `${H * scale}px`;
        rx = Math.floor((W - ROOM_W) / 2); ry = Math.floor((H - ROOM_H) / 2);
        bgDay = bgNight = null;
        draw();
        if (onLayout) onLayout();
    }

    return {
        /** onLayout runs whenever seat positions change (window resized). */
        init(canvasElement, layoutCallback) {
            canvas = canvasElement; stage = canvas.parentElement; onLayout = layoutCallback;
            ctx = canvas.getContext('2d');
            new ResizeObserver(resize).observe(stage);
            resize();
            setInterval(() => {
                if (document.hidden || still.matches) return;
                frame++;
                draw();
            }, 160);
        },
        /** deadIds: players to draw as graves (may lag behind the engine state). */
        update(state, deadIds) {
            players = state.players; phase = state.phase; winner = state.winner; dead = new Set(deadIds);
            draw();
        },
        /** Show who acts: {type, actor, target}, or null to clear. */
        act(next) { action = next ? { ...next, start: frame } : null; draw(); },
        /** Seats in CSS pixels relative to the stage. */
        layout() {
            return players.map((pl, i) => {
                const s = seat(i, players.length);
                return { id: pl.id, x: s.x * scale, feet: s.y * scale, head: (s.y - 21) * scale, below: s.below, unit: scale };
            });
        },
        /** Copy a player's sprite into a small canvas (dialog portrait). */
        portrait(target, id, role) {
            target.width = 18; target.height = 22;
            target.getContext('2d').drawImage(sprite(id, role), 0, 0);
        },
    };
})();
