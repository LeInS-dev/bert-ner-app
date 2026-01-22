// API Configuration
const API_BASE_URL = window.location.origin;
const API_ENDPOINT = `${API_BASE_URL}/api/ner/extract`;

// Sample texts for demonstration
const SAMPLE_TEXTS = [
    "El presidente de Estados Unidos, Joe Biden, se reunió en Washington con líderes de la NASA para discutir el futuro de la exploración espacial.",
    "Barack Obama fue presidente de Estados Unidos de 2009 a 2017. Antes de su presidencia, trabajó como senador por Illinois.",
    "Apple Inc. fue fundada por Steve Jobs, Steve Wozniak y Ronald Wayne en Cupertino, California en 1976.",
    "La Organización Mundial de la Salud (OMS) es un organismo especializado de la Organización de las Naciones Unidas (ONU).",
];

// Entity colors mapping
const ENTITY_COLORS = {
    PER: 'per',
    LOC: 'loc',
    ORG: 'org',
    MISC: 'misc'
};

// Entity label descriptions
const ENTITY_LABELS = {
    PER: 'Person',
    LOC: 'Location',
    ORG: 'Organization',
    MISC: 'Miscellaneous'
};

// DOM Elements
const inputText = document.getElementById('input-text');
const modelSelect = document.getElementById('model-select');
const analyzeBtn = document.getElementById('analyze-btn');
const clearBtn = document.getElementById('clear-btn');
const sampleBtn = document.getElementById('sample-btn');
const loading = document.getElementById('loading');
const error = document.getElementById('error');
const errorMessage = document.getElementById('error-message');
const results = document.getElementById('results');
const highlightedContent = document.getElementById('highlighted-content');
const entitiesContainer = document.getElementById('entities-container');
const entityCount = document.getElementById('entity-count');
const processingTime = document.getElementById('processing-time');
const usedModel = document.getElementById('used-model');

// Event Listeners
analyzeBtn.addEventListener('click', analyzeText);
clearBtn.addEventListener('click', clearAll);
sampleBtn.addEventListener('click', loadSample);

// Enable Enter key for analysis (Ctrl+Enter)
inputText.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') {
        analyzeText();
    }
});

/**
 * Analyze text using BERT NER API
 */
async function analyzeText() {
    const text = inputText.value.trim();

    if (!text) {
        showError('Please enter some text to analyze.');
        return;
    }

    // Show loading
    showLoading(true);
    hideError();
    hideResults();

    try {
        const response = await fetch(API_ENDPOINT, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text: text,
                model: modelSelect.value
            })
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || errorData.message || 'Failed to analyze text');
        }

        const data = await response.json();
        displayResults(data);

    } catch (err) {
        console.error('Error analyzing text:', err);
        showError(err.message || 'An error occurred while analyzing the text');
    } finally {
        showLoading(false);
    }
}

/**
 * Display analysis results
 */
function displayResults(data) {
    // Update stats
    entityCount.textContent = data.entities.length;
    processingTime.textContent = `${data.processing_time_ms}ms`;
    usedModel.textContent = modelSelect.value;

    // Highlight entities in text
    highlightText(data.text, data.entities);

    // Display entities list
    displayEntitiesList(data.entities);

    // Show results
    results.classList.remove('hidden');
}

/**
 * Highlight entities in the original text using safe DOM methods
 */
function highlightText(text, entities) {
    // Clear existing content
    highlightedContent.innerHTML = '';

    if (!entities || entities.length === 0) {
        const p = document.createElement('p');
        p.textContent = text;
        highlightedContent.appendChild(p);
        return;
    }

    // Sort entities by start position
    const sortedEntities = [...entities].sort((a, b) => a.start - b.start);

    // Create paragraph element
    const p = document.createElement('p');

    // Build highlighted text using safe DOM methods
    let lastIndex = 0;

    sortedEntities.forEach((entity) => {
        // Add text before entity
        if (entity.start > lastIndex) {
            p.appendChild(document.createTextNode(text.substring(lastIndex, entity.start)));
        }

        // Create highlighted entity span
        const colorClass = ENTITY_COLORS[entity.label] || 'misc';
        const span = document.createElement('span');
        span.className = `entity-highlight ${colorClass}`;
        span.textContent = entity.text;
        span.title = ENTITY_LABELS[entity.label] || entity.label;
        p.appendChild(span);

        lastIndex = entity.end;
    });

    // Add remaining text
    if (lastIndex < text.length) {
        p.appendChild(document.createTextNode(text.substring(lastIndex)));
    }

    highlightedContent.appendChild(p);
}

/**
 * Display entities as a list using safe DOM methods
 */
function displayEntitiesList(entities) {
    // Clear existing content
    entitiesContainer.innerHTML = '';

    if (!entities || entities.length === 0) {
        const p = document.createElement('p');
        p.style.color = 'var(--text-secondary)';
        p.textContent = 'No entities found.';
        entitiesContainer.appendChild(p);
        return;
    }

    entities.forEach((entity) => {
        const colorClass = ENTITY_COLORS[entity.label] || 'misc';

        // Create entity item div
        const div = document.createElement('div');
        div.className = `entity-item ${colorClass}`;

        // Create label span
        const labelSpan = document.createElement('span');
        labelSpan.className = `entity-label ${colorClass}`;
        labelSpan.textContent = entity.label;

        // Create text span
        const textSpan = document.createElement('span');
        textSpan.className = 'entity-text';
        textSpan.textContent = entity.text;

        // Append elements
        div.appendChild(labelSpan);
        div.appendChild(textSpan);

        // Add confidence if available
        if (entity.confidence !== undefined) {
            const confidenceSpan = document.createElement('span');
            confidenceSpan.className = 'entity-confidence';
            confidenceSpan.textContent = `${(entity.confidence * 100).toFixed(1)}%`;
            div.appendChild(confidenceSpan);
        }

        entitiesContainer.appendChild(div);
    });
}

/**
 * Load sample text
 */
function loadSample() {
    const randomIndex = Math.floor(Math.random() * SAMPLE_TEXTS.length);
    inputText.value = SAMPLE_TEXTS[randomIndex];
    hideError();
    hideResults();
}

/**
 * Clear all fields and results
 */
function clearAll() {
    inputText.value = '';
    hideError();
    hideResults();
}

/**
 * Show loading state
 */
function showLoading(show) {
    if (show) {
        loading.classList.remove('hidden');
        analyzeBtn.disabled = true;
    } else {
        loading.classList.add('hidden');
        analyzeBtn.disabled = false;
    }
}

/**
 * Show error message using safe DOM methods
 */
function showError(message) {
    errorMessage.textContent = message;
    error.classList.remove('hidden');
}

/**
 * Hide error message
 */
function hideError() {
    error.classList.add('hidden');
}

/**
 * Hide results section
 */
function hideResults() {
    results.classList.add('hidden');
}

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    console.log('BERT NER App initialized');
    console.log('API Endpoint:', API_ENDPOINT);
});
