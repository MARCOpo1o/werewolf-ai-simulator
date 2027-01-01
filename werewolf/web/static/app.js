let gameState = null;
let phaseEvents = [];
let eventIndex = 0;
let isSteppingThroughEvents = false;
let autoPlayActive = false;
let autoPlayTimer = null;
let prefetchPromise = null;
let modelCatalog = [];
const healthCache = new Map();
const liveTurnStatus = document.createElement('p');
liveTurnStatus.id = 'live-turn-status';
liveTurnStatus.hidden = true;
liveTurnStatus.setAttribute('role', 'status');
document.querySelector('#center-display .display-content').prepend(liveTurnStatus);

// Deaths already revealed on screen. The engine state is one phase ahead of
// the events being shown, so a victim keeps standing until it is announced.
let shownDead = new Set();

const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, ch => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

/** Pause after the current event in auto play; long texts stay longer. */
function autoPlayDelay(event = isSteppingThroughEvents ? phaseEvents[eventIndex] : null) {
    const speed = document.getElementById('speed-select').value;
    if (speed === 'max') return 0;
    if (!event) return 0;
    const length = (event.payload.text || event.payload.thought || '').length;
    const ms = Math.min(9000, 1400 + length * 22);
    return speed === 'fast' ? ms / 3 : ms;
}

async function fetchState() {
    const response = await fetch('/api/state');
    const data = await response.json();
    if (data.game) {
        gameState = data.game;
        revealAllDeaths();
        renderGame();
        clearCenterDisplay();
        // After a page reload, refill the log with what already happened.
        document.getElementById('event-list').replaceChildren();
        filterDisplayableEvents(gameState.events || []).forEach(addEventToLog);
        const over = Boolean(gameState.winner);
        const btn = document.getElementById('advance-btn');
        btn.disabled = over;
        btn.textContent = over ? 'Game Over' : 'Next Phase';
        document.getElementById('autoplay-btn').disabled = over;
        renderHumanActionPanel();
    }
    return data;
}

async function newGame(payload) {
    const response = await fetch('/api/new', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (data.error) {
        showSetupErrors(data.errors || { request: { message: data.error } });
        return false;
    }
    gameState = data.game;
    phaseEvents = [];
    eventIndex = 0;
    isSteppingThroughEvents = false;
    prefetchPromise = null;
    liveTurnStatus.hidden = true;
    if (autoPlayActive) stopAutoPlay();
    shownDead = new Set();
    document.getElementById('event-list').replaceChildren();
    renderGame();
    clearCenterDisplay();
    const btn = document.getElementById('advance-btn');
    btn.disabled = false;
    btn.textContent = 'Start Game';
    document.getElementById('autoplay-btn').disabled = false;
    renderHumanActionPanel();
    return true;
}

async function fetchModels() {
    const response = await fetch('/api/models');
    const data = await response.json();
    modelCatalog = data.models || [];
    populateModelSelectors();
}

function populateModelSelectors() {
    const selectors = ['quick-model', 'wolf-model', 'villager-model', 'seer-model'];
    const option = model => `<option value="${model.alias}">${model.display_name}</option>`;
    const current = modelCatalog.filter(model => model.tags.includes('current'));
    const earlier = modelCatalog.filter(model => !model.tags.includes('current'));
    const options = `<optgroup label="Current models">${current.map(option).join('')}</optgroup>`
        + `<optgroup label="Earlier models">${earlier.map(option).join('')}</optgroup>`;
    selectors.forEach(id => {
        const select = document.getElementById(id);
        select.innerHTML = options;
    });
    // Prefer a model that can actually run: current, low cost, key configured.
    const ready = current.filter(model => model.key_configured);
    const defaultAlias = (ready.find(model => model.cost_tier === 'low') || ready[0]
        || modelCatalog.find(model => model.key_configured) || current[0] || modelCatalog[0])?.alias;
    document.getElementById('quick-model').value = defaultAlias || '';
    document.getElementById('wolf-model').value = defaultAlias || '';
    document.getElementById('villager-model').value = defaultAlias || '';
    document.getElementById('seer-model').value = defaultAlias || '';
    renderModelDetails();
}

function selectedGameType() {
    return document.querySelector('input[name="game-type"]:checked')?.value || 'quick';
}

function selectedAliases() {
    if (selectedGameType() === 'quick') {
        return [document.getElementById('quick-model').value];
    }
    const aliases = [
        document.getElementById('wolf-model').value,
        document.getElementById('villager-model').value,
    ];
    if (parseInt(document.getElementById('input-seers').value, 10) > 0) {
        aliases.push(document.getElementById('seer-model').value);
    }
    return [...new Set(aliases.filter(Boolean))];
}

function getModel(alias) {
    return modelCatalog.find(model => model.alias === alias);
}

function modelSummary(model) {
    if (!model) return '';
    const ready = model.key_configured ? 'Key configured' : 'Missing API key';
    const experimental = model.experimental ? '<span class="tag experimental">Experimental</span>' : '';
    return `<div class="model-summary">
        <div><strong>${model.display_name}</strong> · ${model.provider} · ${model.speed_tier} speed · ${model.cost_tier} cost</div>
        <p>${model.description}</p>
        <div class="tag-row"><span class="tag ${model.key_configured ? 'ready' : 'missing'}">${ready}</span>${experimental}</div>
    </div>`;
}

function renderModelDetails() {
    const quick = getModel(document.getElementById('quick-model').value);
    document.getElementById('quick-model-detail').innerHTML = modelSummary(quick);
    const assignments = [
        ['Wolves', getModel(document.getElementById('wolf-model').value)],
        ['Village', getModel(document.getElementById('villager-model').value)],
        ['Seer', getModel(document.getElementById('seer-model').value)],
    ];
    document.getElementById('matchup-model-detail').innerHTML = assignments.map(
        ([role, model]) => `<div class="matchup-summary"><span>${role}</span>${modelSummary(model)}</div>`
    ).join('');
}

function updateSetupMode() {
    const matchup = selectedGameType() === 'matchup';
    document.getElementById('quick-model-section').classList.toggle('hidden', matchup);
    document.getElementById('matchup-model-section').classList.toggle('hidden', !matchup);
    renderModelDetails();
    renderCachedHealth();
}

function updateSeerControl() {
    const inactive = parseInt(document.getElementById('input-seers').value, 10) === 0;
    const seerSelect = document.getElementById('seer-model');
    seerSelect.disabled = inactive;
    if (inactive) seerSelect.value = document.getElementById('villager-model').value;
    document.getElementById('seer-inactive-note').classList.toggle('hidden', !inactive);
    renderModelDetails();
    renderCachedHealth();
}

function optionalNumber(id, integer = false) {
    const raw = document.getElementById(id).value.trim();
    if (raw === '') return null;
    const value = Number(raw);
    if (!Number.isFinite(value) || (integer && !Number.isInteger(value))) {
        return raw;
    }
    return value;
}

function generationPayload() {
    return {
        temperature: optionalNumber('input-temperature'),
        top_p: optionalNumber('input-top-p'),
        max_output_tokens: optionalNumber('input-max-tokens', true),
        provider_seed: optionalNumber('input-provider-seed', true),
        structured_output: document.getElementById('input-structured').checked,
    };
}

function customPayload() {
    return {
        generation_config: generationPayload(),
        reasoning_override: document.getElementById('input-reasoning').value || null,
    };
}

function canonicalize(value) {
    if (Array.isArray(value)) return value.map(canonicalize);
    if (value && typeof value === 'object') {
        return Object.keys(value).sort().reduce((out, key) => {
            out[key] = canonicalize(value[key]);
            return out;
        }, {});
    }
    return value;
}

async function healthFingerprint(alias) {
    const canonical = JSON.stringify(canonicalize({ alias, ...customPayload() }));
    const bytes = new TextEncoder().encode(canonical);
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(digest)).map(byte => byte.toString(16).padStart(2, '0')).join('');
}

async function checkSelectedModels() {
    const button = document.getElementById('health-check-btn');
    button.disabled = true;
    button.textContent = 'Checking…';
    clearSetupErrors();
    try {
        for (const alias of selectedAliases()) {
            const key = await healthFingerprint(alias);
            if (!healthCache.has(key)) {
                const response = await fetch(`/api/models/${encodeURIComponent(alias)}/health-check`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(customPayload()),
                });
                healthCache.set(key, await response.json());
            }
        }
        await renderCachedHealth();
    } catch (error) {
        showSetupErrors({ health: { message: error.message } });
    } finally {
        button.disabled = false;
        button.textContent = 'Check selected models';
    }
}

async function renderCachedHealth() {
    const container = document.getElementById('health-status');
    const entries = [];
    for (const alias of selectedAliases()) {
        const key = await healthFingerprint(alias);
        const result = healthCache.get(key);
        const model = getModel(alias);
        const status = result?.status || 'not checked';
        entries.push(`<span class="health-chip health-${status.replace(' ', '-')}">${model?.display_name || alias}: ${status}</span>`);
    }
    container.innerHTML = entries.join('');
}

function showSetupErrors(errors) {
    const container = document.getElementById('setup-errors');
    container.innerHTML = Object.entries(errors).map(([field, error]) =>
        `<div><strong>${field}:</strong> ${error.message || error}</div>`
    ).join('');
    container.classList.remove('hidden');
}

function clearSetupErrors() {
    const container = document.getElementById('setup-errors');
    container.innerHTML = '';
    container.classList.add('hidden');
}

function applyPhaseResult(data) {
    const btn = document.getElementById('advance-btn');
    gameState = data.game;
    renderGame();

    if (data.result.done) {
        // Log what the final phase decided before the result banner covers it.
        if (gameState.human_player_id != null) {
            document.getElementById('event-list').replaceChildren();
            filterDisplayableEvents(gameState.events || []).forEach(addEventToLog);
        } else {
            filterDisplayableEvents(data.result.phase_events || []).forEach(addEventToLog);
        }
        revealAllDeaths();
        renderGame();
        btn.textContent = 'Game Over';
        btn.disabled = true;
        showWinner();
        if (autoPlayActive) stopAutoPlay();
        document.getElementById('autoplay-btn').disabled = true;
        renderHumanActionPanel();
        return;
    }

    phaseEvents = filterDisplayableEvents(data.result.phase_events || []);
    eventIndex = 0;

    if (gameState.human_player_id != null) {
        isSteppingThroughEvents = false;
        revealAllDeaths();
        renderPlayers();
        if (phaseEvents.length > 0) {
            displayEvent(phaseEvents[phaseEvents.length - 1]);
        } else {
            clearCenterDisplay();
        }
        if (gameState.pending_action && autoPlayActive) stopAutoPlay();
        btn.disabled = autoPlayActive;
        btn.textContent = 'Next Phase';
    } else if (phaseEvents.length > 0) {
        isSteppingThroughEvents = true;
        showCurrentEvent();
        updateButtonText();
        btn.disabled = false;
        prefetchNextPhase();
    } else {
        isSteppingThroughEvents = false;
        clearCenterDisplay();
        btn.textContent = 'Next Phase';
        btn.disabled = false;
        prefetchNextPhase();
    }
    document.getElementById('autoplay-btn').disabled = false;
    renderHumanActionPanel();
}

const HUMAN_ACTION_PROMPTS = {
    wolf_chat: 'Whisper to your fellow wolves',
    choose_wolf_kill: 'Choose a player to attack',
    seer_divine: 'Choose a player to investigate',
    speak_public: 'Speak to the village',
    vote: 'Vote to eliminate a player',
    runoff_vote: 'Cast your runoff vote'
};

function renderHumanActionPanel() {
    const pending = gameState?.pending_action;
    const panel = document.getElementById('human-action-panel');
    const form = document.getElementById('human-action-form');
    const error = document.getElementById('human-action-error');
    panel.classList.toggle('hidden', !pending);
    form.replaceChildren();
    error.classList.add('hidden');
    if (!pending) return;

    const advance = document.getElementById('advance-btn');
    advance.disabled = true;
    advance.textContent = 'Your turn';
    document.getElementById('autoplay-btn').disabled = true;
    const { action_type, turn_context, valid_targets, max_chars } = pending;
    const cycle = turn_context?.discussion_cycle;
    document.getElementById('human-action-title').textContent =
        `Your turn: ${HUMAN_ACTION_PROMPTS[action_type]}` +
        (cycle ? ` (${cycle}/${turn_context.total_cycles})` : '');

    const actionButton = (label, action) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = label;
        button.onclick = () => submitHumanAction({ action_type, ...action });
        return button;
    };
    form.onsubmit = event => event.preventDefault();
    if (valid_targets) {
        valid_targets.forEach(id => form.append(actionButton(`Player ${id}`, { target_id: id })));
    } else {
        const input = document.createElement('input');
        input.required = true;
        input.maxLength = max_chars;
        input.placeholder = `Message (up to ${max_chars} characters)`;
        input.setAttribute('aria-label', 'Your message');
        const send = document.createElement('button');
        send.type = 'submit';
        send.textContent = 'Send';
        form.append(input, send);
        if (action_type === 'wolf_chat') form.append(actionButton('Skip', { skip: true }));
        form.onsubmit = event => {
            event.preventDefault();
            submitHumanAction({ action_type, message: input.value });
        };
    }
}

async function submitHumanAction(payload) {
    const gameId = gameState.game_id;
    const form = document.getElementById('human-action-form');
    const controls = [...form.elements];
    const error = document.getElementById('human-action-error');
    if (controls.some(control => control.disabled)) return;
    controls.forEach(control => { control.disabled = true; });
    error.classList.add('hidden');
    try {
        const data = await postLivePhase('/api/human-action/stream', payload);
        if (gameState.game_id !== gameId) return;
        if (data.error) throw new Error(data.error);
        if (data.game.game_id !== gameId) {
            await fetchState();
            return;
        }
        applyPhaseResult(data);
    } catch (err) {
        if (gameState.game_id !== gameId) return;
        error.textContent = err.message;
        error.classList.remove('hidden');
        controls.forEach(control => { control.disabled = false; });
    }
}

async function postLivePhase(url, payload) {
    const gameId = gameState.game_id;
    showThinking({ label: 'Waiting for the other players…', player_id: null });
    let reader;
    try {
        const options = { method: 'POST' };
        if (payload !== undefined) {
            options.headers = { 'Content-Type': 'application/json' };
            options.body = JSON.stringify(payload);
        }
        const response = await fetch(url, options);
        if (!response.ok || !response.body) throw new Error('Could not load the live turn');
        reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
            const { value, done } = await reader.read();
            if (done) throw new Error('Live updates ended before the turn finished. Reload to see the current turn.');
            buffer += decoder.decode(value, { stream: true });
            let boundary;
            while ((boundary = buffer.indexOf('\n\n')) !== -1) {
                const line = buffer.slice(0, boundary);
                buffer = buffer.slice(boundary + 2);
                if (!line.startsWith('data: ')) continue;
                const frame = JSON.parse(line.slice(6));
                if (frame.type === 'complete' || frame.type === 'error') return frame;
                if (gameState.game_id === gameId) applyPhaseProgress(frame);
            }
        }
    } finally {
        if (gameState.game_id === gameId) liveTurnStatus.hidden = true;
        if (reader) await reader.cancel().catch(() => {});
    }
}

function applyPhaseProgress(frame) {
    if (frame.type === 'thinking') {
        if (gameState.phase !== frame.phase) {
            gameState.phase = frame.phase;
            renderGame();
        }
        showThinking(frame);
    } else if (frame.type === 'event') {
        const event = frame.event;
        gameState.events.push(event);
        if (gameState.phase !== event.phase || gameState.round !== event.round) {
            gameState.phase = event.phase;
            gameState.round = event.round;
            renderGame();
        }
        if (isDisplayableEvent(event)) {
            liveTurnStatus.hidden = true;
            displayEvent(event);
            addEventToLog(event);
        }
    }
}

function showThinking({ player_id, label }) {
    liveTurnStatus.textContent = player_id === null ? label : `Player ${player_id} ${label}`;
    liveTurnStatus.hidden = false;
    highlightPlayer(player_id);
    PixelScene.act(null);
}

/** Ask the engine for its next phase. Only one request may be open at a time:
 *  a second one would skip ahead and show the phases out of order. */
function requestPhase() {
    if (!prefetchPromise) {
        prefetchPromise = gameState?.human_player_id != null
            ? postLivePhase('/api/advance/stream')
            : fetch('/api/advance', { method: 'POST' }).then(r => r.json());
    }
    return prefetchPromise;
}

function prefetchNextPhase() {
    if (gameState?.winner || gameState?.human_player_id != null) return;
    requestPhase().catch(() => {});  // reported when the phase is shown
}

/** The next phase, from the prefetch if there is one. Null if a new game began. */
async function takeNextPhase() {
    const request = requestPhase();
    try {
        const data = await request;
        return prefetchPromise === request ? data : null;
    } finally {
        if (prefetchPromise === request) prefetchPromise = null;
    }
}

async function advancePhase() {
    if (gameState?.pending_action) return;
    if (gameState?.human_player_id != null && prefetchPromise) return;
    const btn = document.getElementById('advance-btn');

    if (isSteppingThroughEvents) {
        eventIndex++;
        if (eventIndex < phaseEvents.length) {
            showCurrentEvent();
            updateButtonText();
        } else {
            isSteppingThroughEvents = false;
            clearCenterDisplay();
            btn.textContent = 'Next Phase';
            btn.disabled = false;
            prefetchNextPhase();
        }
        return;
    }

    btn.disabled = true;
    btn.textContent = 'Loading...';

    try {
        const data = await takeNextPhase();
        if (!data) return;
        if (data.error) {
            alert('Error: ' + data.error);
            btn.disabled = false;
            btn.textContent = 'Next Phase';
            return;
        }
        applyPhaseResult(data);
    } catch (err) {
        alert('Error: ' + err.message);
        btn.disabled = false;
        btn.textContent = 'Next Phase';
    }
}

function stopAutoPlay() {
    autoPlayActive = false;
    if (autoPlayTimer) {
        clearTimeout(autoPlayTimer);
        autoPlayTimer = null;
    }
    const abtn = document.getElementById('autoplay-btn');
    abtn.textContent = 'Auto Play';
    abtn.classList.remove('auto-playing');
    if (!gameState || !gameState.winner) {
        const btn = document.getElementById('advance-btn');
        btn.disabled = gameState?.human_player_id != null && Boolean(prefetchPromise);
        if (isSteppingThroughEvents) updateButtonText();
        else btn.textContent = btn.disabled ? 'Loading...' : 'Next Phase';
    }
}

function toggleAutoPlay() {
    if (!gameState || gameState.winner || gameState.pending_action) return;
    if (autoPlayActive) {
        stopAutoPlay();
        return;
    }
    if (gameState.human_player_id != null && prefetchPromise) return;
    autoPlayActive = true;
    document.getElementById('autoplay-btn').textContent = 'Pause';
    document.getElementById('autoplay-btn').classList.add('auto-playing');
    document.getElementById('advance-btn').disabled = true;
    autoPlayTick();
}

function autoPlayTick() {
    if (!autoPlayActive) return;

    if (isSteppingThroughEvents && eventIndex < phaseEvents.length) {
        eventIndex++;
        showCurrentEvent();
        updateButtonText();
        autoPlayTimer = setTimeout(autoPlayTick, autoPlayDelay());
        return;
    }

    if (isSteppingThroughEvents && eventIndex >= phaseEvents.length) {
        isSteppingThroughEvents = false;
        clearCenterDisplay();
    }

    (async () => {
        let data;
        try {
            data = await takeNextPhase();
        } catch (err) {
            alert('Error: ' + err.message);
            stopAutoPlay();
            return;
        }
        if (!data) return;
        if (data.error) {
            alert('Error: ' + data.error);
            stopAutoPlay();
            return;
        }
        applyPhaseResult(data);
        if (gameState.winner || !autoPlayActive) return;
        const lastLiveEvent = gameState.human_player_id != null
            ? phaseEvents[phaseEvents.length - 1] : undefined;
        autoPlayTimer = setTimeout(autoPlayTick, autoPlayDelay(lastLiveEvent));
    })();
}

function filterDisplayableEvents(events) {
    return events.filter(isDisplayableEvent);
}

function isDisplayableEvent(e) {
    return (
        e.type === 'message' ||
        e.type === 'thought' ||
        e.type === 'vote' ||
        e.type === 'death_announcement' ||
        e.type === 'elimination' ||
        e.type === 'divine_result' ||
        e.type === 'kill' ||
        e.type === 'runoff_announcement' ||
        e.type === 'no_elimination'
    );
}

function updateButtonText() {
    const btn = document.getElementById('advance-btn');
    const remaining = phaseEvents.length - eventIndex - 1;
    if (remaining > 0) {
        btn.textContent = `Next (${remaining} more)`;
    } else {
        btn.textContent = 'End Phase';
    }
}

const nameTag = (id, prefix = 'Player ') =>
    `<b class="${getRoleClass(getPlayer(id))}">${prefix}${id}</b>`;

/** What the dialog box and the scene show for one event. */
function describeEvent(event) {
    const { speaker_id: speaker, payload } = event;
    switch (event.type) {
        case 'message': {
            const whisper = event.channel === 'werewolf';
            return { css: whisper ? 'speech whisper' : 'speech', face: speaker,
                hint: whisper ? 'whispers to the wolves' : 'says',
                html: escapeHtml(payload.text), scene: { type: whisper ? 'whisper' : 'message', actor: speaker } };
        }
        case 'thought':
            return { css: 'thought', face: speaker, hint: 'thinks (hidden from the others)',
                html: escapeHtml(payload.thought), scene: { type: 'thought', actor: speaker } };
        case 'vote':
            return { css: 'action', face: speaker, hint: payload.vote_stage === 'runoff' ? 'runoff vote' : 'votes',
                html: `Votes to eliminate ${nameTag(payload.target_id)}.`,
                scene: { type: 'vote', actor: speaker, target: payload.target_id } };
        case 'divine_result':
            return { css: 'action seer-turn', face: speaker, hint: 'looks into the night',
                html: `${nameTag(payload.target_id)} is ${payload.is_werewolf
                    ? '<b class="result wolf">A WEREWOLF</b>' : '<b class="result village">NOT A WOLF</b>'}`,
                scene: { type: 'divine', actor: speaker, target: payload.target_id } };
        case 'death_announcement':
        case 'elimination': {
            const victim = payload.victim_id ?? payload.eliminated_id;
            const byWolves = payload.cause === 'wolf_kill';
            const role = getPlayer(victim)?.role || 'unknown';
            return { css: 'death', face: victim, hint: byWolves ? 'was killed by the wolves' : 'was voted out',
                html: role === 'unknown' && gameState.human_player_id != null
                    ? 'Their role will be revealed shortly.'
                    : `Their role was <b class="result ${getRoleClass(getPlayer(victim))}">${escapeHtml(role.toUpperCase())}</b>`,
                scene: null, dies: victim };
        }
        case 'kill':
            return { css: 'death', title: 'The wolves', html: `They have chosen their target: ${nameTag(payload.victim_id)}.`,
                scene: { type: 'kill', target: payload.victim_id } };
        case 'runoff_announcement':
            return { css: 'action', title: 'The vote is tied',
                html: `Runoff between ${payload.candidates.map(id => nameTag(id)).join(' and ')}. Only they can be voted for.`, scene: null };
        case 'no_elimination':
            return { css: 'action', title: 'The runoff is tied', html: 'No one is eliminated today.', scene: null };
        default:
            return { css: '', title: '', html: '', scene: null };
    }
}

function setDialog({ css = '', face = null, title = '', hint = '', html = '' }) {
    const display = document.getElementById('center-display');
    display.className = css;
    const portrait = document.getElementById('dialog-portrait');
    const player = face === null ? null : getPlayer(face);
    portrait.classList.toggle('hidden', !player);
    if (player) PixelScene.portrait(portrait, player.id, player.role);
    document.getElementById('dialog-name').innerHTML = player
        ? `${nameTag(player.id)} <span class="speaker-role">${player.role}</span> <span class="display-hint">${hint}</span>`
        : `<b>${title}</b>`;
    const text = document.getElementById('dialog-text');
    text.innerHTML = html;
    text.scrollTop = 0;
}

function showCurrentEvent() {
    const event = phaseEvents[eventIndex];
    if (!event) return;
    displayEvent(event);
    addEventToLog(event);
}

function displayEvent(event) {
    const view = describeEvent(event);
    if (view.dies !== undefined) {
        shownDead.add(view.dies);
        renderPlayers();
    }
    setDialog(view);
    PixelScene.act(view.scene);
    highlightPlayer(view.face);
}

function highlightPlayer(playerId) {
    document.querySelectorAll('.player-card').forEach(card =>
        card.classList.toggle('active', card.dataset.playerId === String(playerId)));
}

function revealAllDeaths() {
    shownDead = new Set(gameState.players.filter(p => !p.alive).map(p => p.id));
}

const PHASE_NOTES = {
    setup: 'Everyone has taken a seat. The first night is about to fall.',
    night_wolf_chat: 'The village sleeps. The wolves are awake.',
    night_wolf_kill: 'The wolves have made their choice.',
    night_seer: 'The seer closes the book. Dawn is near.',
    day_announce: 'The village wakes up and counts who is left.',
    day_discuss: 'Everyone has spoken.',
    day_vote: 'The ballots are counted.',
};

function clearCenterDisplay() {
    PixelScene.act(null);
    highlightPlayer(null);
    if (!gameState) return;
    if (gameState.winner) {
        setDialog({ title: 'The game is over', html: gameState.winner === 'wolf'
            ? 'The wolves have taken the village.' : 'The village has driven out every wolf.' });
    } else {
        setDialog({ title: formatPhase(gameState.phase), html: PHASE_NOTES[gameState.phase] || '' });
    }
}

function getPlayer(id) {
    return gameState?.players?.find(p => p.id === id);
}

function getRoleClass(player) {
    if (!player) return '';
    if (player.role === 'werewolf') return 'wolf';
    if (player.role === 'seer') return 'seer';
    return player.role === 'villager' ? 'village' : '';
}

function renderGame() {
    if (!gameState) return;

    document.getElementById('round-info').textContent = `Round: ${gameState.round}`;
    document.getElementById('phase-info').textContent = `Phase: ${formatPhase(gameState.phase)}`;
    const assignments = gameState.model_assignment || {};
    const activeAliases = [...new Set(Object.values(assignments)
        .filter(item => item.active !== false)
        .map(item => item.alias || item.requested_model)
        .filter(Boolean))];
    document.getElementById('model-info').textContent = activeAliases.length
        ? `Models: ${activeAliases.join(' vs ')}` : 'Model: -';
    const human = getPlayer(gameState.human_player_id);
    const badge = document.getElementById('human-player-info');
    badge.classList.toggle('hidden', !human);
    if (human) {
        const wolves = human.role === 'werewolf'
            ? gameState.players.filter(p => p.role === 'werewolf' && p.id !== human.id).map(p => `P${p.id}`) : [];
        badge.textContent = `You: Player ${human.id} (${human.role})` +
            (wolves.length ? ` · Fellow wolves: ${wolves.join(', ')}` : '');
    }

    document.body.classList.toggle('night', !gameState.winner && gameState.phase.startsWith('night'));
    renderPlayers();
    renderWinner();
}

function formatPhase(phase) {
    if (phase === 'day_assess' && gameState?.human_player_id != null) return 'Day - Reflection';
    const phases = {
        'setup': 'Setup',
        'night_wolf_chat': 'Night - Wolf Chat',
        'night_wolf_kill': 'Night - Wolf Kill',
        'night_seer': 'Night - Seer',
        'day_announce': 'Day - Announcement',
        'day_discuss': 'Day - Discussion',
        'day_vote': 'Day - Vote'
    };
    return phases[phase] || phase;
}

function modelForRole(role) {
    const item = gameState.model_assignment?.[role];
    return item ? (item.alias || item.requested_model || '') : '';
}

/** Name tags over the canvas. They are buttons, so the scene works by keyboard. */
function renderPlayers() {
    if (!gameState) return;
    PixelScene.update(gameState, shownDead);
    // Count what has been revealed, so the header does not spoil a pending death.
    const standing = gameState.players.filter(p => !shownDead.has(p.id));
    const wolves = gameState.human_player_id == null
        ? standing.filter(p => p.role === 'werewolf').length
        : gameState.alive_wolves + gameState.players.filter(p => !p.alive &&
            p.role === 'werewolf' && !shownDead.has(p.id)).length;
    document.getElementById('team-counts').textContent = `Wolves: ${wolves} | Villagers: ${standing.length - wolves}`;
    const circle = document.getElementById('player-circle');
    const active = circle.querySelector('.player-card.active')?.dataset.playerId;
    circle.replaceChildren(...PixelScene.layout().map(seat => {
        const player = getPlayer(seat.id);
        const card = document.createElement('button');
        card.type = 'button';
        card.className = `player-card ${getRoleClass(player)}`;
        card.classList.toggle('dead', shownDead.has(player.id));
        card.classList.toggle('below', seat.below);
        card.classList.toggle('active', active === String(player.id));
        card.dataset.playerId = player.id;
        card.style.left = `${seat.x}px`;
        card.style.top = `${seat.below ? seat.feet : seat.head}px`;
        card.style.setProperty('--sprite', `${22 * seat.unit}px`);
        const model = modelForRole(player.role);
        card.title = `Player ${player.id}, ${player.role}${model ? `, ${model}` : ''}`;
        const you = player.id === gameState.human_player_id ? '<span class="you-badge">YOU</span>' : '';
        card.innerHTML = `<span class="player-tag"><b>P${player.id}</b>${you}<small>${player.role}</small></span>`;
        card.onclick = () => showMemoryModal(player.id);
        return card;
    }));
}

function addEventToLog(event) {
    const list = document.getElementById('event-list');
    const item = document.createElement('div');
    item.className = 'event-item ' + event.type;
    item.innerHTML = formatEventForLog(event);
    list.appendChild(item);
    list.scrollTop = list.scrollHeight;
}

function formatEventForLog(event) {
    const pid = event.speaker_id !== null ? `P${event.speaker_id}` : '';

    switch (event.type) {
        case 'phase_change':
            return `<strong>— ${formatPhase(event.payload.new_phase)} —</strong>`;
        case 'message': {
            const channel = event.channel === 'werewolf' ? ' (wolf)' : '';
            const text = gameState?.human_player_id != null
                ? event.payload.text : truncate(event.payload.text, 90);
            return `💬 ${pid}${channel}: "${escapeHtml(text)}"`;
        }
        case 'thought':
            return `💭 ${pid}: "${escapeHtml(truncate(event.payload.thought, 70))}"`;
        case 'vote':
            return `🗳️ ${event.payload.vote_stage === 'runoff' ? 'Runoff · ' : ''}${pid} → P${event.payload.target_id}`;
        case 'elimination':
            return `⚰️ <strong>P${event.payload.eliminated_id}</strong> eliminated (${event.payload.eliminated_role})`;
        case 'death_announcement':
            const cause = event.payload.cause === 'wolf_kill' ? '🐺 killed' : '🗳️ voted out';
            return `💀 P${event.payload.victim_id} ${cause}`;
        case 'divine_result':
            const result = event.payload.is_werewolf ? '🐺 WOLF!' : '✓ clear';
            return `🔮 ${pid} → P${event.payload.target_id}: ${result}`;
        case 'game_status':
            return `📊 Wolves: ${event.payload.alive_wolves}, Village: ${event.payload.alive_villagers}`;
        case 'win':
            return `🏆 <strong>${event.payload.winner.toUpperCase()} WINS!</strong>`;
        case 'kill':
            return `🐺 Wolves target P${event.payload.victim_id}`;
        case 'runoff_announcement':
            return `⚖️ Vote tied! Runoff: ${event.payload.candidates.map(c => `P${c}`).join(' vs ')}`;
        case 'no_elimination':
            return `🤝 Runoff tied — no elimination today`;
        default:
            return escapeHtml(JSON.stringify(event.payload));
    }
}

function truncate(text, maxLen) {
    if (!text) return '';
    if (text.length <= maxLen) return text;
    return text.substring(0, maxLen - 3) + '...';
}

function showWinner() {
    const display = document.getElementById('winner-display');
    if (gameState.winner) {
        display.classList.remove('hidden', 'wolf-win', 'village-win');
        display.classList.add(gameState.winner === 'wolf' ? 'wolf-win' : 'village-win');
        const result = document.createElement('span');
        result.textContent = gameState.winner === 'wolf' ? 'WOLVES WIN!' : 'VILLAGE WINS!';
        const report = document.createElement('a');
        report.href = `/games/${encodeURIComponent(gameState.game_id)}`;
        report.textContent = 'Open forensic report';
        report.className = 'winner-report-link';
        display.replaceChildren(result, report);
        clearCenterDisplay();
    }
}

function renderWinner() {
    const display = document.getElementById('winner-display');
    if (gameState.winner) {
        showWinner();
    } else {
        display.classList.add('hidden');
    }
}

function showMemoryModal(playerId) {
    const modal = document.getElementById('memory-modal');
    const playerIdSpan = document.getElementById('memory-player-id');
    const content = document.getElementById('memory-content');

    const player = getPlayer(playerId);
    playerIdSpan.textContent = `${playerId} (${player?.role || 'unknown'})`;

    const playerEvents = gameState.events.filter(e =>
        e.speaker_id === playerId ||
        (e.payload && (e.payload.victim_id === playerId || e.payload.target_id === playerId || e.payload.eliminated_id === playerId))
    );

    content.innerHTML = playerEvents.map(e => {
        return `<div class="event-item ${e.type}">${formatEventForLog(e)}</div>`;
    }).join('') || '<p>No events for this player yet.</p>';

    modal.classList.remove('hidden');
}

function hideMemoryModal() {
    document.getElementById('memory-modal').classList.add('hidden');
}

function showNewGameModal() {
    clearSetupErrors();
    document.getElementById('new-game-modal').classList.remove('hidden');
    renderCachedHealth();
}

function hideNewGameModal() {
    document.getElementById('new-game-modal').classList.add('hidden');
}

function randomizeHumanSeed() {
    if (document.getElementById('input-human-player').checked) {
        document.getElementById('input-seed').value = Math.floor(Math.random() * 2 ** 32);
    }
}

document.getElementById('input-human-player').addEventListener('change', randomizeHumanSeed);

document.getElementById('new-game-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const nPlayers = parseInt(document.getElementById('input-players').value);
    const nWolves = parseInt(document.getElementById('input-wolves').value);
    const nSeers = parseInt(document.getElementById('input-seers').value);
    const seed = parseInt(document.getElementById('input-seed').value);
    const humanPlayer = document.getElementById('input-human-player').checked;
    const payload = {
        n_players: nPlayers,
        n_wolves: nWolves,
        n_seers: nSeers,
        seed,
        ...(humanPlayer ? { human_player: true } : {}),
        discussion_cycles: parseInt(document.getElementById('input-cycles').value, 10),
        belief_snapshots: document.getElementById('input-snapshots').checked,
        ...customPayload(),
    };
    if (selectedGameType() === 'quick') {
        payload.model = document.getElementById('quick-model').value;
    } else {
        payload.role_models = {
            werewolf: document.getElementById('wolf-model').value,
            villager: document.getElementById('villager-model').value,
            seer: document.getElementById('seer-model').value,
        };
    }
    const started = await newGame(payload);
    if (started) {
        hideNewGameModal();
        randomizeHumanSeed();
    }
});

document.querySelectorAll('input[name="game-type"]').forEach(input =>
    input.addEventListener('change', updateSetupMode));
document.querySelectorAll('.model-select').forEach(select =>
    select.addEventListener('change', () => {
        if (select.id === 'villager-model') updateSeerControl();
        else renderModelDetails();
        renderCachedHealth();
    }));
document.getElementById('input-seers').addEventListener('change', updateSeerControl);
document.getElementById('health-check-btn').addEventListener('click', checkSelectedModels);
const healthRelevantControls = [
    'input-temperature',
    'input-top-p',
    'input-max-tokens',
    'input-provider-seed',
    'input-structured',
    'input-reasoning',
];
healthRelevantControls.forEach(id => {
    const element = document.getElementById(id);
    element.addEventListener('input', renderCachedHealth);
    element.addEventListener('change', renderCachedHealth);
});

document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' && e.code !== 'Enter') return;
    if (document.querySelector('.modal:not(.hidden)')) return;
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable) return;
    if (e.target.closest('#human-action-panel')) return;
    if (!gameState || gameState.winner) return;
    if (e.code === 'Space') e.preventDefault();
    advancePhase();
});

document.addEventListener('DOMContentLoaded', () => {
    PixelScene.init(document.getElementById('scene'), renderPlayers);
    return Promise.all([fetchState(), fetchModels()]);
});
