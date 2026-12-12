/**
 * Humanity Badge - Content Script
 * Injects into all web pages to detect and verify users
 */

(function() {
    'use strict';

    console.log('🤖 Humanity Badge Extension Loaded');

    // Configuration
    const CONFIG = {
        ENABLED: true,
        AUTO_DETECT: true,
        CHALLENGE_PHRASE: "I am a real human being",
        THRESHOLD: 70,
        HIGH_RISK_SELECTORS: [
            'form[action*="login"]',
            'form[action*="signin"]',
            'form[action*="payment"]',
            'form[action*="transfer"]',
            'form[action*="checkout"]',
            'button[type="submit"]',
            'input[type="submit"]'
        ]
    };

    // State
    let isVerifying = false;
    let verificationOverlay = null;

    // Listen for form submissions
    if (CONFIG.AUTO_DETECT) {
        document.addEventListener('submit', handleFormSubmit, true);

        // Also detect button clicks on high-risk pages
        document.addEventListener('click', handleClick, true);
    }

    function handleFormSubmit(e) {
        const form = e.target;

        // Check if this is a high-risk form
        if (isHighRiskForm(form) && !form.hasAttribute('data-humanity-verified')) {
            e.preventDefault();
            e.stopPropagation();

            console.log('🚨 High-risk form detected, showing challenge');
            showHumanityChallenge(form);
        }
    }

    function handleClick(e) {
        const target = e.target;

        // Check if clicking a submit button
        if ((target.tagName === 'BUTTON' || target.tagName === 'INPUT') &&
            target.type === 'submit') {

            const form = target.closest('form');
            if (form && isHighRiskForm(form) && !form.hasAttribute('data-humanity-verified')) {
                e.preventDefault();
                e.stopPropagation();

                console.log('🚨 High-risk action detected, showing challenge');
                showHumanityChallenge(form);
            }
        }
    }

    function isHighRiskForm(form) {
        if (!form) return false;

        const action = form.action.toLowerCase();
        const html = form.innerHTML.toLowerCase();

        // Check form action
        const highRiskKeywords = ['login', 'signin', 'payment', 'transfer', 'checkout', 'register'];
        if (highRiskKeywords.some(keyword => action.includes(keyword))) {
            return true;
        }

        // Check form content
        if (html.includes('password') || html.includes('credit') || html.includes('card')) {
            return true;
        }

        return false;
    }

    function showHumanityChallenge(originalForm) {
        if (isVerifying) return;
        isVerifying = true;

        // Create overlay
        verificationOverlay = createOverlay(originalForm);
        document.body.appendChild(verificationOverlay);

        // Focus on input
        setTimeout(() => {
            const input = verificationOverlay.querySelector('#humanity-input');
            if (input) input.focus();
        }, 100);
    }

    function createOverlay(originalForm) {
        const overlay = document.createElement('div');
        overlay.id = 'humanity-badge-overlay';
        overlay.innerHTML = `
            <div class="humanity-modal">
                <div class="humanity-header">
                    <div class="humanity-logo">🤖</div>
                    <h2>Humanity Verification</h2>
                    <p>Quick verification required for security</p>
                </div>

                <div class="humanity-body">
                    <div class="challenge-section">
                        <label>Type this phrase:</label>
                        <div class="challenge-text">"${CONFIG.CHALLENGE_PHRASE}"</div>
                        <input
                            type="text"
                            id="humanity-input"
                            placeholder="Start typing here..."
                            autocomplete="off"
                            spellcheck="false"
                        />
                    </div>

                    <div class="mouse-section">
                        <label>Move your mouse naturally:</label>
                        <div id="humanity-mouse-area">
                            <span class="mouse-icon">🖱️</span>
                            <span class="mouse-hint">Move cursor here</span>
                        </div>
                    </div>

                    <div class="progress-section">
                        <div class="progress-label">
                            <span>Humanity Score</span>
                            <span id="humanity-score-text">0%</span>
                        </div>
                        <div class="progress-bar">
                            <div class="progress-fill" id="humanity-progress">0%</div>
                        </div>
                    </div>

                    <div id="humanity-status" class="status-section"></div>
                </div>

                <div class="humanity-footer">
                    <button id="humanity-cancel" class="btn-secondary">Cancel</button>
                    <button id="humanity-verify" class="btn-primary" disabled>Verify</button>
                </div>
            </div>
        `;

        // Setup event handlers
        setupChallengeHandlers(overlay, originalForm);

        return overlay;
    }

    function setupChallengeHandlers(overlay, originalForm) {
        const input = overlay.querySelector('#humanity-input');
        const mouseArea = overlay.querySelector('#humanity-mouse-area');
        const verifyBtn = overlay.querySelector('#humanity-verify');
        const cancelBtn = overlay.querySelector('#humanity-cancel');
        const progress = overlay.querySelector('#humanity-progress');
        const scoreText = overlay.querySelector('#humanity-score-text');

        // Data collection
        let keystrokeData = [];
        let mouseData = [];
        let lastKeyTime = null;
        let startTime = Date.now();

        // Keystroke capture
        input.addEventListener('keydown', (e) => {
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

            updateProgress();
            checkCompletion();
        });

        // Mouse capture
        let lastMouseTime = Date.now();
        mouseArea.addEventListener('mousemove', (e) => {
            const now = Date.now();
            if (now - lastMouseTime > 10) {
                const rect = mouseArea.getBoundingClientRect();
                mouseData.push({
                    x: e.clientX - rect.left,
                    y: e.clientY - rect.top,
                    timestamp: now
                });
                lastMouseTime = now;
                updateProgress();
            }
        });

        // Update progress bar
        function updateProgress() {
            if (keystrokeData.length < 5 || mouseData.length < 10) {
                return;
            }

            // Send to background for analysis
            chrome.runtime.sendMessage({
                action: 'quickScore',
                data: { keystrokeData, mouseData }
            }, (response) => {
                if (response && response.score !== undefined) {
                    const score = Math.round(response.score);
                    progress.style.width = score + '%';
                    progress.textContent = score + '%';
                    scoreText.textContent = score + '%';

                    if (score >= CONFIG.THRESHOLD) {
                        progress.classList.add('human');
                        progress.classList.remove('bot');
                    } else {
                        progress.classList.add('bot');
                        progress.classList.remove('human');
                    }
                }
            });
        }

        // Check if ready to verify
        function checkCompletion() {
            const typed = input.value.toLowerCase().trim();
            const target = CONFIG.CHALLENGE_PHRASE.toLowerCase();

            if (typed === target && keystrokeData.length >= 15 && mouseData.length >= 30) {
                verifyBtn.disabled = false;
                verifyBtn.classList.add('ready');
            }
        }

        // Verify button click
        verifyBtn.addEventListener('click', () => {
            verifyBtn.disabled = true;
            verifyBtn.textContent = 'Analyzing...';

            // Send to background for full analysis
            chrome.runtime.sendMessage({
                action: 'fullAnalysis',
                data: { keystrokeData, mouseData }
            }, (response) => {
                handleVerificationResult(response, overlay, originalForm);
            });
        });

        // Cancel button
        cancelBtn.addEventListener('click', () => {
            removeOverlay();
        });
    }

    function handleVerificationResult(response, overlay, originalForm) {
        const statusDiv = overlay.querySelector('#humanity-status');
        const verifyBtn = overlay.querySelector('#humanity-verify');

        if (!response || response.error) {
            statusDiv.innerHTML = `
                <div class="status-error">
                    ❌ Verification failed. Please try again.
                </div>
            `;
            verifyBtn.textContent = 'Try Again';
            verifyBtn.disabled = false;
            return;
        }

        const score = Math.round(response.score);
        const isHuman = score >= CONFIG.THRESHOLD;

        if (isHuman) {
            // HUMAN VERIFIED
            statusDiv.innerHTML = `
                <div class="status-success">
                    <div class="success-icon">✅</div>
                    <h3>Verified Human!</h3>
                    <p>Score: ${score}%</p>
                    <p class="time">Verified in ${response.time}s</p>
                </div>
            `;

            // Mark form as verified
            originalForm.setAttribute('data-humanity-verified', 'true');

            // Auto-submit after 1 second
            setTimeout(() => {
                removeOverlay();

                // Trigger original form submission
                if (originalForm.requestSubmit) {
                    originalForm.requestSubmit();
                } else {
                    originalForm.submit();
                }
            }, 1000);

            // Log audit
            logAudit({
                result: 'APPROVED',
                score: score,
                timestamp: new Date().toISOString(),
                url: window.location.href
            });

        } else {
            // BOT DETECTED
            statusDiv.innerHTML = `
                <div class="status-error">
                    <div class="error-icon">❌</div>
                    <h3>Bot Detected</h3>
                    <p>Score: ${score}%</p>
                    <p class="warning">This action has been blocked for security.</p>
                </div>
            `;

            verifyBtn.style.display = 'none';

            // Log security alert
            logAudit({
                result: 'BLOCKED',
                score: score,
                timestamp: new Date().toISOString(),
                url: window.location.href,
                severity: 'HIGH'
            });

            // Send alert to background
            chrome.runtime.sendMessage({
                action: 'securityAlert',
                data: {
                    type: 'BOT_DETECTED',
                    score: score,
                    url: window.location.href
                }
            });
        }
    }

    function removeOverlay() {
        if (verificationOverlay) {
            verificationOverlay.remove();
            verificationOverlay = null;
        }
        isVerifying = false;
    }

    function logAudit(data) {
        // Send to background for storage
        chrome.runtime.sendMessage({
            action: 'logAudit',
            data: data
        });
    }

    // Listen for messages from background
    chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
        if (request.action === 'triggerChallenge') {
            const form = document.querySelector('form');
            if (form) {
                showHumanityChallenge(form);
            }
        }

        sendResponse({ success: true });
    });

})();
