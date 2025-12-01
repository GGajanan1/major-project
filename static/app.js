let startTime;

async function predictNews() {
    const text = document.getElementById('newsText').value.trim();
    const predictBtn = document.getElementById('predictBtn');

    if (!text) {
        showError('Please enter some news text to analyze.');
        return;
    }

    // Start timing
    startTime = Date.now();

    // Update UI state
    setLoading(true);
    hideError();
    hideResults();

    // Disable button
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text })
        });

        const data = await response.json();
        const processingTime = Date.now() - startTime;

        if (data.success) {
            displayResult(data.result, processingTime);
        } else {
            showError(data.message || 'Prediction failed');
        }
    } catch (err) {
        showError('Network error. Please try again.');
    } finally {
        setLoading(false);
        predictBtn.disabled = false;
        predictBtn.innerHTML = '<i class="fas fa-search"></i> Analyze Article';
    }
}

function displayResult(result, processingTime) {
    const predictionBadge = document.getElementById('predictionBadge');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceValue = document.getElementById('confidenceValue');
    const realProb = document.getElementById('realProb');
    const fakeProb = document.getElementById('fakeProb');
    const realBar = document.getElementById('realBar');
    const fakeBar = document.getElementById('fakeBar');
    const similarArticles = document.getElementById('similarArticles');
    const processingTimeEl = document.getElementById('processingTime');
    const results = document.getElementById('results');

    // Set prediction badge
    predictionBadge.className = `prediction-badge ${result.prediction.toLowerCase()}`;
    predictionBadge.innerHTML = `
        <i class="fas fa-${result.prediction.toLowerCase() === 'real' ? 'check-circle' : 'times-circle'}"></i>
        ${result.prediction}
    `;

    // Set confidence
    const confidencePercent = (result.confidence * 100).toFixed(1);
    confidenceFill.style.width = `${confidencePercent}%`;
    confidenceFill.className = `confidence-fill ${result.prediction.toLowerCase()}`;
    confidenceValue.textContent = `${confidencePercent}%`;

    // Set probabilities
    const realPercent = (result.probabilities.real * 100).toFixed(1);
    const fakePercent = (result.probabilities.fake * 100).toFixed(1);

    realProb.textContent = `${realPercent}%`;
    fakeProb.textContent = `${fakePercent}%`;
    realBar.style.width = `${realPercent}%`;
    fakeBar.style.width = `${fakePercent}%`;

    // Set stats
    similarArticles.textContent = result.similar_articles;
    processingTimeEl.textContent = `${processingTime}ms`;

    // Show results with animation
    results.style.display = 'block';
    results.classList.add('slide-up');

    // Smooth scroll to results
    results.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function setLoading(loading) {
    const loadingEl = document.getElementById('loading');
    loadingEl.style.display = loading ? 'block' : 'none';
    if (loading) {
        loadingEl.classList.add('fade-in');
    }
}

function showError(message) {
    const error = document.getElementById('error');
    const errorMessage = document.getElementById('errorMessage');
    errorMessage.textContent = message;
    error.style.display = 'block';
    error.classList.add('fade-in');
}

function hideError() {
    document.getElementById('error').style.display = 'none';
}

function hideResults() {
    const results = document.getElementById('results');
    results.style.display = 'none';
    results.classList.remove('slide-up');
}

function clearAll() {
    document.getElementById('newsText').value = '';
    hideError();
    hideResults();
    setLoading(false);
}

function clearText() {
    document.getElementById('newsText').value = '';
}

async function pasteText() {
    try {
        const text = await navigator.clipboard.readText();
        document.getElementById('newsText').value = text;
    } catch (err) {
        // Fallback for older browsers
        const textarea = document.getElementById('newsText');
        textarea.focus();
        document.execCommand('paste');
    }
}

// Keyboard shortcuts
document.addEventListener('keydown', function(e) {
    if (e.ctrlKey || e.metaKey) {
        switch(e.key) {
            case 'Enter':
                e.preventDefault();
                predictNews();
                break;
            case 'l':
                e.preventDefault();
                clearAll();
                break;
        }
    }
});

// Auto-resize textarea
document.getElementById('newsText').addEventListener('input', function() {
    this.style.height = 'auto';
    this.style.height = this.scrollHeight + 'px';
});

// Initialize
document.addEventListener('DOMContentLoaded', function() {
    // Add loading animation to initially hidden elements
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('fade-in');
            }
        });
    }, observerOptions);

    // Observe elements that should animate in
    document.querySelectorAll('.hero, .input-section').forEach(el => {
        observer.observe(el);
    });
});
