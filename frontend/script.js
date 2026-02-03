let currentModel = '';

function setActiveModel(type) {
    currentModel = type;

    const denseCard = document.getElementById('card-dense');
    const sparseCard = document.getElementById('card-sparse');

    if (type === 'dense') {
        denseCard.classList.add('active');
        sparseCard.classList.remove('active');
    } else {
        sparseCard.classList.add('active');
        denseCard.classList.remove('active');
    }
}

function previewImage() {
    const fileInput = document.getElementById('imageInput');
    const file = fileInput.files[0];

    if (file) {
        const preview = document.getElementById('preview');
        const placeholder = document.getElementById('placeholder-text');
        const heatmap = document.getElementById('heatmap');
        const heatmapPlaceholder = document.getElementById('heatmap-placeholder');

        preview.src = URL.createObjectURL(file);
        preview.style.display = 'block';
        placeholder.classList.add('hidden');

        heatmap.style.display = 'none';
        heatmap.src = '';
        heatmapPlaceholder.classList.remove('hidden');

        document.getElementById('countText').innerText = "0.00";
    }
}

async function uploadImage() {
    if (!currentModel) {
        alert("Proszę wybrać scenariusz: Tłum Zbity lub Tłum Rozproszony.");
        return;
    }

    const fileInput = document.getElementById('imageInput');
    const file = fileInput.files[0];
    if (!file) {
        alert("Proszę wybrać zdjęcie do analizy.");
        return;
    }

    const loader = document.getElementById('loader');
    const countText = document.getElementById('countText');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const heatmapImg = document.getElementById('heatmap');
    const heatmapPlaceholder = document.getElementById('heatmap-placeholder');

    loader.classList.remove('hidden');
    analyzeBtn.disabled = true;
    analyzeBtn.style.opacity = "0.5";

    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_type', currentModel);

    try {
        const response = await fetch('http://127.0.0.1:8000/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error("Błąd serwera");

        const data = await response.json();

        countText.innerText = data.count;

        if (data.heatmap) {
            heatmapImg.src = data.heatmap;
            heatmapImg.style.display = 'block';
            heatmapPlaceholder.classList.add('hidden');
        }

    } catch (e) {
        console.error(e);
        alert("Wystąpił błąd podczas łączenia z API.");
    } finally {
        loader.classList.add('hidden');
        analyzeBtn.disabled = false;
        analyzeBtn.style.opacity = "1";
    }
}