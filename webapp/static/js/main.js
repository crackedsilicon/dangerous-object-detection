// Dangerous Object Detection - Web App JavaScript

document.addEventListener("DOMContentLoaded", function () {
    const videoInput = document.getElementById("videoInput");
    const selectedFile = document.getElementById("selectedFile");
    const uploadForm = document.getElementById("uploadForm");
    const submitBtn = document.getElementById("submitBtn");
    const dropZone = document.getElementById("dropZone");

    // Show selected file name
    if (videoInput) {
        videoInput.addEventListener("change", function () {
            if (this.files && this.files[0]) {
                const file = this.files[0];
                const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
                selectedFile.textContent = `Selected: ${file.name} (${sizeMB} MB)`;
            }
        });
    }

    // Form submission - show loading state
    if (uploadForm) {
        uploadForm.addEventListener("submit", function () {
            if (videoInput.files.length === 0) return;

            submitBtn.disabled = true;
            submitBtn.querySelector(".btn-text").style.display = "none";
            submitBtn.querySelector(".btn-loading").style.display = "inline";
        });
    }

    // Drag and drop visual feedback
    if (dropZone) {
        dropZone.addEventListener("dragover", function (e) {
            e.preventDefault();
            this.style.borderColor = "#00d4ff";
            this.style.background = "rgba(0, 212, 255, 0.05)";
        });

        dropZone.addEventListener("dragleave", function () {
            this.style.borderColor = "";
            this.style.background = "";
        });

        dropZone.addEventListener("drop", function () {
            this.style.borderColor = "";
            this.style.background = "";
        });
    }
});
