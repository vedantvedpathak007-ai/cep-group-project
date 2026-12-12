/**
 * Advanced Neural Network Scorer for Humanity Badge
 * Uses a simple feed-forward neural network for classification
 */
class NeuralNetworkScorer {
    constructor() {
        // Pre-trained weights (simplified for demo)
        // In production, these would come from TensorFlow.js training
        this.weights = {
            layer1: this.initializeWeights(12, 24), // Input to hidden layer 1
            layer2: this.initializeWeights(24, 12), // Hidden layer 1 to 2
            layer3: this.initializeWeights(12, 1)   // Hidden layer 2 to output
        };

        this.biases = {
            layer1: new Array(24).fill(0).map(() => Math.random() * 0.1),
            layer2: new Array(12).fill(0).map(() => Math.random() * 0.1),
            layer3: [0]
        };
    }

    initializeWeights(inputSize, outputSize) {
        const weights = [];
        for (let i = 0; i < outputSize; i++) {
            weights[i] = [];
            for (let j = 0; j < inputSize; j++) {
                // Xavier initialization
                weights[i][j] = (Math.random() * 2 - 1) * Math.sqrt(6 / (inputSize + outputSize));
            }
        }
        return weights;
    }

    relu(x) {
        return Math.max(0, x);
    }

    sigmoid(x) {
        return 1 / (1 + Math.exp(-x));
    }

    forwardPass(layer, weights, biases, activationFn) {
        const output = [];
        for (let i = 0; i < weights.length; i++) {
            let sum = biases[i];
            for (let j = 0; j < layer.length; j++) {
                sum += layer[j] * weights[i][j];
            }
            output.push(activationFn(sum));
        }
        return output;
    }

    predict(features) {
        // Normalize features (0-1 range)
        const normalized = this.normalizeFeatures(features);

        // Layer 1 (ReLU activation)
        const hidden1 = this.forwardPass(
            normalized,
            this.weights.layer1,
            this.biases.layer1,
            this.relu
        );

        // Layer 2 (ReLU activation)
        const hidden2 = this.forwardPass(
            hidden1,
            this.weights.layer2,
            this.biases.layer2,
            this.relu
        );

        // Output layer (Sigmoid activation for 0-1 probability)
        const output = this.forwardPass(
            hidden2,
            this.weights.layer3,
            this.biases.layer3,
            this.sigmoid
        );

        // Return humanity probability (0-100%)
        return output[0] * 100;
    }

    normalizeFeatures(features) {
        // Feature normalization ranges (empirically determined)
        const ranges = {
            avgHoldTime: [30, 200],
            stdHoldTime: [5, 100],
            avgFlightTime: [50, 300],
            stdFlightTime: [20, 150],
            avgMouseSpeed: [100, 2000],
            stdMouseSpeed: [50, 1000],
            avgJitter: [5, 100],
            stdJitter: [2, 50],
            typingSpeed: [2, 12],
            rhythmConsistency: [0.1, 2.0],
            mouseSmoothness: [10, 500],
            pauseRatio: [0, 0.3]
        };

        const normalized = [];
        const keys = Object.keys(ranges);

        for (let i = 0; i < features.length; i++) {
            const [min, max] = ranges[keys[i]];
            const value = features[i];
            // Min-max normalization
            normalized.push(Math.max(0, Math.min(1, (value - min) / (max - min))));
        }

        return normalized;
    }

    // Adversarial detection: Flag perfect scores as suspicious
    detectAdversarial(score, features) {
        if (score > 99) {
            return {
                isAdversarial: true,
                reason: "Score too perfect - likely AI mimicking human"
            };
        }

        // Check for unnatural consistency
        if (features.stdHoldTime < 3 && features.stdFlightTime < 10) {
            return {
                isAdversarial: true,
                reason: "Timing too consistent for human"
            };
        }

        return { isAdversarial: false };
    }
}

// Advanced Feature Extractor with additional metrics
class AdvancedFeatureExtractor {
    constructor() {
        this.keystrokeHistory = [];
        this.mouseHistory = [];
    }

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

    median(arr) {
        if (arr.length === 0) return 0;
        const sorted = [...arr].sort((a, b) => a - b);
        const mid = Math.floor(sorted.length / 2);
        return sorted.length % 2 === 0
            ? (sorted[mid - 1] + sorted[mid]) / 2
            : sorted[mid];
    }

    extractAdvancedFeatures(keystrokeData, mouseData) {
        // Filter valid data
        const validKeys = keystrokeData.filter(k => k.holdTime !== null && k.holdTime > 0);
        const flightTimes = validKeys.map(k => k.flightTime).filter(f => f > 0 && f < 5000);
        const holdTimes = validKeys.map(k => k.holdTime);

        if (validKeys.length < 10 || mouseData.length < 20) {
            return null;
        }

        // Keystroke features
        const avgHoldTime = this.mean(holdTimes);
        const stdHoldTime = this.std(holdTimes);
        const avgFlightTime = this.mean(flightTimes);
        const stdFlightTime = this.std(flightTimes);

        // Timing features
        const totalTime = (validKeys[validKeys.length-1].timestamp - validKeys[0].timestamp) / 1000;
        const typingSpeed = validKeys.length / totalTime;

        // Rhythm analysis
        const rhythmConsistency = stdFlightTime / avgFlightTime;
        const pauseCount = flightTimes.filter(f => f > 500).length;
        const pauseRatio = pauseCount / flightTimes.length;

        // Mouse features
        const speeds = [];
        const jitters = [];
        const accelerations = [];

        for (let i = 1; i < mouseData.length; i++) {
            const dx = mouseData[i].x - mouseData[i-1].x;
            const dy = mouseData[i].y - mouseData[i-1].y;
            const dt = mouseData[i].timestamp - mouseData[i-1].timestamp;

            if (dt > 0) {
                const distance = Math.sqrt(dx*dx + dy*dy);
                const speed = distance / dt * 1000;
                speeds.push(speed);

                const jitter = Math.abs(dx) + Math.abs(dy);
                jitters.push(jitter);

                if (i > 1 && speeds.length > 1) {
                    const accel = Math.abs(speeds[speeds.length-1] - speeds[speeds.length-2]);
                    accelerations.push(accel);
                }
            }
        }

        const avgMouseSpeed = this.mean(speeds);
        const stdMouseSpeed = this.std(speeds);
        const avgJitter = this.mean(jitters);
        const stdJitter = this.std(jitters);
        const mouseSmoothness = this.mean(accelerations);

        // Return 12D feature vector + metadata
        return {
            features: [
                avgHoldTime,
                stdHoldTime,
                avgFlightTime,
                stdFlightTime,
                avgMouseSpeed,
                stdMouseSpeed,
                avgJitter,
                stdJitter,
                typingSpeed,
                rhythmConsistency,
                mouseSmoothness,
                pauseRatio
            ],
            metadata: {
                keystrokeCount: validKeys.length,
                mousePointCount: mouseData.length,
                totalTime: totalTime,
                pauseCount: pauseCount,
                avgSpeed: avgMouseSpeed,
                typingSpeed: typingSpeed
            },
            raw: {
                holdTimes,
                flightTimes,
                speeds,
                jitters
            }
        };
    }

    // Behavioral fingerprinting (for future user baseline)
    createFingerprint(features) {
        const crypto = window.crypto || window.msCrypto;
        const data = new TextEncoder().encode(JSON.stringify(features));

        return crypto.subtle.digest('SHA-256', data).then(hash => {
            return Array.from(new Uint8Array(hash))
                .map(b => b.toString(16).padStart(2, '0'))
                .join('');
        });
    }
}

// Export for use in extension and demo
if (typeof window !== 'undefined') {
    window.NeuralNetworkScorer = NeuralNetworkScorer;
    window.AdvancedFeatureExtractor = AdvancedFeatureExtractor;
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { NeuralNetworkScorer, AdvancedFeatureExtractor };
}
