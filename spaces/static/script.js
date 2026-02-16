// ============================================================
// Sheria AI — Chat Logic
// ============================================================

let history = [];
let isWaiting = false;

const messagesEl  = document.getElementById('messages');
const welcomeEl   = document.getElementById('welcome');
const typingEl    = document.getElementById('typing');
const inputEl     = document.getElementById('userInput');
const sendBtn     = document.getElementById('sendBtn');

// ── Input handling ──

inputEl.addEventListener('input', () => {
    sendBtn.disabled = !inputEl.value.trim() || isWaiting;
});

function handleKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (inputEl.value.trim() && !isWaiting) sendMessage();
    }
}

function autoResize(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 150) + 'px';
}

// ── Section switching ──

function switchSection(name) {
    document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));

    document.getElementById('section-' + name).classList.add('active');
    document.querySelector(`.nav-btn[data-section="${name}"]`).classList.add('active');

    // Close sidebar on mobile
    document.getElementById('sidebar').classList.remove('open');
}

function toggleSidebar() {
    document.getElementById('sidebar').classList.toggle('open');
}

// Close sidebar when clicking outside on mobile
document.addEventListener('click', (e) => {
    const sidebar = document.getElementById('sidebar');
    const menuBtn = document.querySelector('.menu-btn');
    if (sidebar.classList.contains('open') &&
        !sidebar.contains(e.target) &&
        !menuBtn.contains(e.target)) {
        sidebar.classList.remove('open');
    }
});

// ── Example cards ──

function sendExample(el) {
    const text = el.querySelector('span:last-child').textContent;
    inputEl.value = text;
    sendMessage();
}

// ── Send message ──

async function sendMessage() {
    const message = inputEl.value.trim();
    if (!message || isWaiting) return;

    isWaiting = true;
    sendBtn.disabled = true;
    inputEl.value = '';
    inputEl.style.height = 'auto';

    // Hide welcome screen
    if (welcomeEl) welcomeEl.style.display = 'none';

    // Add user message
    appendMessage('user', message);

    // Show typing
    typingEl.style.display = 'flex';
    scrollToBottom();

    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, history }),
        });

        const data = await res.json();
        const botReply = data.response || 'Sorry, I could not generate a response.';

        // Update history
        history.push({ user: message, bot: botReply });

        // Hide typing, add bot message
        typingEl.style.display = 'none';
        appendMessage('bot', botReply);

    } catch (err) {
        typingEl.style.display = 'none';
        appendMessage('bot', 'Connection error. Please try again.');
    }

    isWaiting = false;
    sendBtn.disabled = !inputEl.value.trim();
    inputEl.focus();
}

// ── Render message ──

function appendMessage(role, text) {
    const div = document.createElement('div');
    div.className = `message ${role}`;

    const avatarHTML = role === 'bot'
        ? `<div class="message-avatar"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="3"/><path d="M12 3v18M3 12l4-4m0 8l-4-4m18 0l-4 4m0-8l4 4"/></svg></div>`
        : `<div class="message-avatar">You</div>`;

    const senderName = role === 'bot' ? 'Sheria AI' : 'You';

    div.innerHTML = `
        ${avatarHTML}
        <div class="message-body">
            <div class="message-sender">${senderName}</div>
            <div class="message-text">${formatResponse(text)}</div>
        </div>
    `;

    messagesEl.appendChild(div);
    scrollToBottom();
}

// ── Format bot response ──

function formatResponse(text) {
    // Escape HTML
    text = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

    // Bold: **text**
    text = text.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

    // Bullet points: lines starting with - or *
    text = text.replace(/^[\-\*]\s+(.+)$/gm, '<li>$1</li>');
    // Wrap consecutive <li> in <ul>
    text = text.replace(/((?:<li>.*<\/li>\n?)+)/g, '<ul>$1</ul>');

    // Paragraphs: split by double newlines
    const parts = text.split(/\n{2,}/);
    if (parts.length > 1) {
        text = parts.map(p => {
            p = p.trim();
            if (p.startsWith('<ul>') || p.startsWith('<li>')) return p;
            return `<p>${p}</p>`;
        }).join('');
    }

    // Single newlines to <br> (but not inside <ul>)
    text = text.replace(/(?<!<\/li>)\n(?!<)/g, '<br>');

    return text;
}

// ── Scroll ──

function scrollToBottom() {
    const container = document.querySelector('.chat-container');
    requestAnimationFrame(() => {
        container.scrollTop = container.scrollHeight;
    });
}
