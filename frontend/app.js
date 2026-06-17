document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const dropZone = document.getElementById('drop-zone');
    const fileUpload = document.getElementById('file-upload');
    const fileNameDisplay = document.getElementById('file-name');
    const transcribeBtn = document.getElementById('transcribe-btn');
    
    const uploadSection = document.querySelector('.upload-section');
    const loadingState = document.getElementById('loading-state');
    const resultsSection = document.getElementById('results-section');
    
    const summaryDuration = document.getElementById('summary-duration');
    const summarySegments = document.getElementById('summary-segments');
    const summaryDoctor = document.getElementById('summary-doctor');
    const summaryPatient = document.getElementById('summary-patient');
    const transcriptContent = document.getElementById('transcript-content');
    const copyBtn = document.getElementById('copy-btn');

    let selectedFile = null;

    // Drag and Drop Events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('active');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('active');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    });

    fileUpload.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            const file = files[0];
            // Simple validation
            if (file.type.startsWith('audio/') || file.name.endsWith('.wav') || file.name.endsWith('.mp3')) {
                selectedFile = file;
                fileNameDisplay.innerHTML = `<strong>Selected:</strong> ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
                fileNameDisplay.style.color = 'var(--text-main)';
                transcribeBtn.disabled = false;
            } else {
                fileNameDisplay.innerHTML = 'Please select a valid audio file (WAV, MP3)';
                fileNameDisplay.style.color = 'var(--danger)';
                transcribeBtn.disabled = true;
                selectedFile = null;
            }
        }
    }

    // Transcribe Button Click
    transcribeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // UI State: Loading
        uploadSection.classList.add('hidden');
        resultsSection.classList.add('hidden');
        loadingState.classList.remove('hidden');

        // Form Data
        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            // API Call
            const response = await fetch('/api/transcribe', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(data.error || 'Transcription failed');
            }

            // Populate Data
            renderResults(data);

            // UI State: Success
            loadingState.classList.add('hidden');
            resultsSection.classList.remove('hidden');

        } catch (error) {
            alert(`Error: ${error.message}`);
            
            // Revert UI State
            loadingState.classList.add('hidden');
            uploadSection.classList.remove('hidden');
        }
    });

    function renderResults(data) {
        // Summary
        summaryDuration.innerText = `${data.summary.duration_seconds}s`;
        summarySegments.innerText = data.summary.total_segments;
        summaryDoctor.innerText = data.summary.doctor_segments;
        summaryPatient.innerText = data.summary.patient_segments;

        // Transcript
        transcriptContent.innerHTML = ''; // Clear previous
        
        let fullTextForCopy = '';

        data.transcript.forEach((segment, index) => {
            fullTextForCopy += `[${segment.timestamp}] ${segment.speaker}: ${segment.text}\n`;

            const bubble = document.createElement('div');
            bubble.className = `chat-bubble speaker-${segment.speaker}`;
            bubble.style.animationDelay = `${index * 0.1}s`; // Staggered animation
            
            bubble.innerHTML = `
                <div class="bubble-meta">
                    <span>${segment.speaker}</span>
                    <span>${segment.timestamp}</span>
                </div>
                <div class="bubble-text">${segment.text}</div>
            `;
            
            transcriptContent.appendChild(bubble);
        });

        // Copy Feature
        copyBtn.onclick = () => {
            navigator.clipboard.writeText(fullTextForCopy).then(() => {
                const originalText = copyBtn.innerHTML;
                copyBtn.innerHTML = '<i class="fa-solid fa-check"></i> Copied';
                copyBtn.style.color = 'var(--secondary)';
                copyBtn.style.borderColor = 'var(--secondary)';
                
                setTimeout(() => {
                    copyBtn.innerHTML = originalText;
                    copyBtn.style.color = '';
                    copyBtn.style.borderColor = '';
                }, 2000);
            });
        };
    }
});
