/**
 * Humanity Badge - Demo Website JavaScript
 * Real-time bot detection through behavioral biometrics
 */

// Data collection arrays
let keystrokeData = [];
let mouseData = [];
let lastKeyTime = null;
let startTime = null;

// DOM elements
const input = document.getElementById('typing-input');
const mouseArea = document.getElementById('mouse-area');
const progressBar = document.getElementById('progress');
const result = document.getElementById('result');
const analyzing = document.getElementById('analyzing');
const stats = document.getElementById('stats');

// Target phrase
const targetPhrase = "i am a real human being";

// Feature Extractor (simplified version)
class FeatureExtractor {
    mean(arr) {
        if (arr.length === 0) return 0;
        return arr.reduce((a, b) => a + b, 0) / arr.length;
    }

    std(arr) {
        if (arr.length === 0) return 0;
        const avg = this.mean(arr);
        const squareDiffs = arr.map(x => Math.pow(x - avg, 2));
        return Math.sqrt(this.mean(squareDiffs));
    }

    extractFeatures(keystrokeData, mouseData) {
        // Keystroke features
        const validKeys = keystrokeData.filter(k => k.holdTime !== null && k.holdTime > 0);
        const holdTimes = validKeys.map(k => k.holdTime);
        const flightTimes = validKeys.map(k => k.flightTime).filter(f => f > 0 && f < 5000);

        // Mouse features
        const speeds = [];
        const jitters = [];

        for (let i = 1; i < mouseData.length; i++) {
            const dx = mouseData[i].x - mouseData[i-1].x;
            const dy = mouseData[i].y - mouseData[i-1].y;
            const dt = mouseData[i].timestamp - mouseData[i-1].timestamp;

            if (dt > 0) {
                const distance = Math.sqrt(dx*dx + dy*dy);
                const speed = distance / dt * 1000;
                speeds.push(speed);
                jitters.push(Math.abs(dx) + Math.abs(dy));
            }
        }

        return {
            avgHoldTime: this.mean(holdTimes),
            stdHoldTime: this.std(holdTimes),
            avgFlightTime: this.mean(flightTimes),
            stdFlightTime: this.std(flightTimes),
            avgMouseSpeed: this.mean(speeds),
            stdMouseSpeed: this.std(speeds),
            avgJitter: this.mean(jitters),
            typingSpeed: validKeys.length / ((validKeys[validKeys.length-1]?.timestamp - validKeys[0]?.timestamp) / 1000 || 1),
            rhythmConsistency: flightTimes.length > 0 ? this.std(flightTimes) / this.mean(flightTimes) : 0,
            pauseRatio: flightTimes.filter(f => f > 500).length / flightTimes.length
        };
    }
}

const extractor = new FeatureExtractor();

// Keystroke event listeners
input.addEventListener('keydown', (e) => {
    if (!startTime) startTime = Date.now();

    const now = Date.now();
    keystrokeData.push({
        key: e.key,
        keyCode: e.keyCode,
        timestamp: now,
        holdTime: null,
        flightTime: lastKeyTime ? now - lastKeyTime : 0
    });
    lastKeyTime = now;
});

input.addEventListener('keyup', (e) => {
    const now = Date.now();
    const downEvent = keystrokeData.find(k =>
        k.key === e.key && k.holdTime === null
    );

    if (downEvent) {
        downEvent.holdTime = now - downEvent.timestamp;
    }

    // Check if phrase is complete
    checkCompletion();
});

// Mouse event listeners
let lastMouseTime = Date.now();
let lastMouseX = 0;
let lastMouseY = 0;

mouseArea.addEventListener('mousemove', (e) => {
    const now = Date.now();
    const rect = mouseArea.getBoundingClientRect();

    if (now - lastMouseTime > 10) {
        mouseData.push({
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
            timestamp: now
        });

        lastMouseTime = now;
        lastMouseX = e.clientX;
        lastMouseY = e.clientY;
    }

    // Update progress bar in real-time
    updateProgressBar();
});

// Real-time progress update
function updateProgressBar() {
    if (keystrokeData.length < 5 || mouseData.length < 10) {
        return;
    }

    const score = calculateScore();
    progressBar.style.width = score + '%';
    progressBar.textContent = Math.round(score) + '%';

    if (score >= 70) {
        progressBar.classList.remove('bot');
        progressBar.classList.add('human');
    } else {
        progressBar.classList.remove('human');
        progressBar.classList.add('bot');
    }
}

// Check if typing is complete
function checkCompletion() {
    const typed = input.value.toLowerCase().trim();

    if (typed === targetPhrase && keystrokeData.length >= 10 && mouseData.length >= 20) {
        analyzeAndDisplay();
    }
}

// Calculate humanity score
function calculateScore() {
    if (keystrokeData.length < 5 || mouseData.length < 10) {
        return 0;
    }

    const features = extractor.extractFeatures(keystrokeData, mouseData);

    let score = 100; // Start with perfect score

    // Bot indicators (subtract points)

    // 1. Too consistent = bot (humans vary)
    if (features.stdHoldTime < 10) {
        score -= 25; // Very consistent hold times
    }
    if (features.stdFlightTime < 20) {
        score -= 20; // Very consistent flight times
    }

    // 2. Too perfect rhythm = bot
    if (features.rhythmConsistency < 0.2) {
        score -= 20; // Perfect rhythm
    }

    // 3. No mouse jitter = bot (humans have micro-movements)
    if (features.avgJitter < 5) {
        score -= 20; // No jitter
    }

    // 4. Unrealistic typing speed
    if (features.typingSpeed > 15 || features.typingSpeed < 1) {
        score -= 15; // Too fast or too slow
    }

    // 5. No pauses = bot
    if (features.pauseRatio < 0.05) {
        score -= 10; // No natural pauses
    }

    // 6. Mouse too smooth
    if (features.stdMouseSpeed < 50) {
        score -= 10; // Too consistent mouse speed
    }

    // Ensure score is between 0-100
    return Math.max(0, Math.min(100, score));
}

// Analyze and display results
function analyzeAndDisplay() {
    // Show analyzing animation
    analyzing.style.display = 'block';
    input.disabled = true;

    setTimeout(() => {
        const features = extractor.extractFeatures(keystrokeData, mouseData);
        const score = calculateScore();

        // Hide analyzing
        analyzing.style.display = 'none';

        // Show result
        result.style.display = 'block';
        stats.style.display = 'grid';

        if (score >= 70) {
            result.className = 'human';
            result.innerHTML = `
                <h2>✅ HUMAN DETECTED!</h2>
                <p style="font-size: 24px; margin: 10px 0;">Humanity Score: <strong>${Math.round(score)}%</strong></p>
                <p>Your behavioral patterns indicate natural human interaction.</p>
                <p style="margin-top: 10px; font-size: 14px;">✓ Verification successful in ${((Date.now() - startTime) / 1000).toFixed(2)}s</p>
            `;
        } else {
            result.className = 'bot';
            result.innerHTML = `
                <h2>❌ BOT DETECTED!</h2>
                <p style="font-size: 24px; margin: 10px 0;">Humanity Score: <strong>${Math.round(score)}%</strong></p>
                <p>Your behavioral patterns are too consistent to be human.</p>
                <p style="margin-top: 10px; font-size: 14px;">⚠️ Suspicious activity flagged</p>
            `;
        }

        // Display stats
        document.getElementById('stat-typing-speed').textContent = features.typingSpeed.toFixed(1);
        document.getElementById('stat-mouse-speed').textContent = features.avgMouseSpeed.toFixed(0);
        document.getElementById('stat-rhythm').textContent = (features.rhythmConsistency * 100).toFixed(0);
        document.getElementById('stat-final').textContent = Math.round(score) + '%';

        // Log to console for debugging
        console.log('🤖 Humanity Badge Analysis:');
        console.log('Features:', features);
        console.log('Score:', score);
        console.log('Keystroke Data Points:', keystrokeData.length);
        console.log('Mouse Data Points:', mouseData.length);

    }, 2000); // 2 second delay for effect
}

// Add "Try Again" functionality
document.addEventListener('DOMContentLoaded', () => {
    console.log('🤖 Humanity Badge Demo Loaded!');
    console.log('Start typing to begin detection...');
});

// Reset function (optional)
function reset() {
    keystrokeData = [];
    mouseData = [];
    lastKeyTime = null;
    startTime = null;
    input.value = '';
    input.disabled = false;
    progressBar.style.width = '0%';
    progressBar.textContent = '0%';
    progressBar.className = 'progress-fill';
    result.style.display = 'none';
    stats.style.display = 'none';
    analyzing.style.display = 'none';
}

// Add keyboard shortcut to reset (Ctrl+R or Cmd+R)
document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'r') {
        e.preventDefault();
        reset();
    }
});
