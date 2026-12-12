/**
 * Feature Extractor - Extracts 12 behavioral features
 * From keystroke timing and mouse movement patterns
 */
class FeatureExtractor {

    extractKeystrokeFeatures(keystrokeData) {
        // Filter valid keystrokes (must have holdTime)
        const validKeys = keystrokeData.filter(k => k.holdTime !== null && k.holdTime > 0);

        if (validKeys.length < 5) {
            return null;  // Not enough data
        }

        // Extract timing data
        const holdTimes = validKeys.map(k => k.holdTime);
        const flightTimes = validKeys.map(k => k.flightTime).filter(f => f > 0 && f < 5000);

        if (flightTimes.length < 3) {
            return null;
        }

        return {
            avgHoldTime: this.mean(holdTimes),
            stdHoldTime: this.std(holdTimes),
            maxHoldTime: Math.max(...holdTimes),
            minHoldTime: Math.min(...holdTimes),
            avgFlightTime: this.mean(flightTimes),
            stdFlightTime: this.std(flightTimes),
            typingSpeed: keystrokeData.length / ((keystrokeData[keystrokeData.length-1].timestamp - keystrokeData[0].timestamp) / 1000),
            rhythmConsistency: this.calculateRhythmConsistency(flightTimes)
        };
    }

    extractMouseFeatures(mouseData) {
        if (mouseData.length < 10) {
            return null;
        }

        // Calculate speeds and jitters
        const speeds = [];
        const jitters = [];

        for (let i = 1; i < mouseData.length; i++) {
            const dx = mouseData[i].x - mouseData[i-1].x;
            const dy = mouseData[i].y - mouseData[i-1].y;
            const dt = mouseData[i].timestamp - mouseData[i-1].timestamp;

            if (dt > 0) {
                const distance = Math.sqrt(dx*dx + dy*dy);
                const speed = distance / dt * 1000; // pixels per second
                speeds.push(speed);

                const jitter = Math.abs(dx) + Math.abs(dy);
                jitters.push(jitter);
            }
        }

        return {
            avgSpeed: this.mean(speeds),
            stdSpeed: this.std(speeds),
            avgJitter: this.mean(jitters),
            stdJitter: this.std(jitters),
            mouseSmoothness: this.calculateMouseSmoothness(speeds)
        };
    }

    extractCombinedFeatures(keystrokeData, mouseData) {
        const kFeatures = this.extractKeystrokeFeatures(keystrokeData);
        const mFeatures = this.extractMouseFeatures(mouseData);

        if (!kFeatures || !mFeatures) {
            return null;
        }

        // Return 12-dimensional feature vector
        return {
            features: [
                kFeatures.avgHoldTime,
                kFeatures.stdHoldTime,
                kFeatures.avgFlightTime,
                kFeatures.stdFlightTime,
                mFeatures.avgSpeed,
                mFeatures.stdSpeed,
                mFeatures.avgJitter,
                mFeatures.stdJitter,
                kFeatures.typingSpeed,
                kFeatures.rhythmConsistency,
                mFeatures.mouseSmoothness,
                this.calculatePauseRatio(keystrokeData)
            ],
            details: { ...kFeatures, ...mFeatures }
        };
    }

    // Helper functions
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

    calculateRhythmConsistency(flightTimes) {
        if (flightTimes.length < 2) return 0;
        const avg = this.mean(flightTimes);
        const stdDev = this.std(flightTimes);
        // Coefficient of variation (lower = more consistent)
        return avg > 0 ? stdDev / avg : 0;
    }

    calculateMouseSmoothness(speeds) {
        if (speeds.length < 2) return 0;
        // Calculate acceleration changes (smoothness indicator)
        let totalAccelChange = 0;
        for (let i = 1; i < speeds.length; i++) {
            totalAccelChange += Math.abs(speeds[i] - speeds[i-1]);
        }
        return totalAccelChange / speeds.length;
    }

    calculatePauseRatio(keystrokeData) {
        // Count pauses (>500ms between keys)
        let pauseCount = 0;
        for (let i = 1; i < keystrokeData.length; i++) {
            if (keystrokeData[i].flightTime > 500) {
                pauseCount++;
            }
        }
        return keystrokeData.length > 0 ? pauseCount / keystrokeData.length : 0;
    }
}

// Make available globally
if (typeof window !== 'undefined') {
    window.FeatureExtractor = FeatureExtractor;
}
