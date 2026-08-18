    let uploadedFilename = "image";
    const fileInput = document.getElementById('file-input');
    const uploadArea = document.getElementById('upload-area');
    const previewContainer = document.getElementById('preview-container');

    const originalImage = document.getElementById('original-image');
    const evidenceImage = document.getElementById('evidence-image');
    const evidenceTitle = document.getElementById('evidence-title');
    const evidenceCaption = document.getElementById('evidence-caption');
    const advancedModeToggle = document.getElementById('advanced-mode-toggle');
    const advancedEvidenceTabs = document.getElementById('advanced-evidence-tabs');

    const resultDiv = document.getElementById('result');
    const loading = document.getElementById('loading');
    const zoomLevels = {};
    const minZoom = 1;
    const maxZoom = 3;
    const zoomStep = 0.25;
    let currentAnalysisImages = {};

    function fitViewerToImage(image) {
      const viewer = image.closest('.image-viewer');
      if (!viewer || !image.naturalWidth || !image.naturalHeight) return;

      const imageRatio = image.naturalWidth / image.naturalHeight;
      const fittedHeight = viewer.clientWidth / imageRatio;
      viewer.style.height = `${Math.min(480, Math.max(220, fittedHeight))}px`;
    }

    [originalImage, evidenceImage].forEach((image) => {
      image.addEventListener('load', () => fitViewerToImage(image));
    });

    window.addEventListener('resize', () => {
      [originalImage, evidenceImage].forEach(fitViewerToImage);
    });

    const evidenceDetails = {
      highlight: {
        title: 'Forensic Attention Regions',
        caption: 'Red/yellow outlines show strong ELA and noise inconsistencies on the face. This is a supporting localisation view, not pixel-level segmentation.'
      },
      overlay: {
        title: 'ELA + Noise Overlay',
        caption: 'Bright or strongly colored areas = suspicious editing traces. These regions have unusual ELA/noise patterns compared with the rest of the image.'
      },
      ela: {
        title: 'ELA Difference Map',
        caption: 'Bright areas = different compression traces. This may happen when part of an image was edited, pasted, or saved differently.'
      },
      noise: {
        title: 'Noise Residual Map',
        caption: 'Bright areas = unusual image noise. Edited regions can have noise patterns that do not match nearby areas.'
      }
    };

    uploadArea.addEventListener('dragover', (e) => {
      e.preventDefault();
      uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));

    uploadArea.addEventListener('drop', (e) => {
      e.preventDefault();
      uploadArea.classList.remove('dragover');
      const files = e.dataTransfer.files;
      if (files.length > 0) uploadFile(files[0]);
    });

    fileInput.addEventListener('change', (e) => {
      if (e.target.files.length > 0) uploadFile(e.target.files[0]);
    });

    function setImageZoom(imageId, zoom, pointerEvent = null) {
      const image = document.getElementById(imageId);
      const viewer = image.closest('.image-viewer');
      const controls = document.querySelector(`.zoom-controls[data-target="${imageId}"]`);
      const zoomValue = controls ? controls.querySelector('.zoom-value') : null;
      const previousZoom = zoomLevels[imageId] || 1;
      let relativeX = 0.5;
      let relativeY = 0.5;

      if (viewer && pointerEvent) {
        const rect = viewer.getBoundingClientRect();
        const pointerX = pointerEvent.clientX - rect.left;
        const pointerY = pointerEvent.clientY - rect.top;
        relativeX = (viewer.scrollLeft + pointerX) / Math.max(viewer.scrollWidth, 1);
        relativeY = (viewer.scrollTop + pointerY) / Math.max(viewer.scrollHeight, 1);
      }

      zoomLevels[imageId] = Math.min(maxZoom, Math.max(minZoom, zoom));
      image.style.width = `${zoomLevels[imageId] * 100}%`;
      image.classList.toggle('zoomed', zoomLevels[imageId] > 1);

      if (zoomValue) {
        zoomValue.textContent = `${Math.round(zoomLevels[imageId] * 100)}%`;
      }

      if (viewer && pointerEvent && zoomLevels[imageId] !== previousZoom) {
        requestAnimationFrame(() => {
          const rect = viewer.getBoundingClientRect();
          viewer.scrollLeft = (relativeX * viewer.scrollWidth) - (pointerEvent.clientX - rect.left);
          viewer.scrollTop = (relativeY * viewer.scrollHeight) - (pointerEvent.clientY - rect.top);
        });
      }
    }

    function resetAllZooms() {
      ['original-image', 'evidence-image'].forEach((imageId) => {
        setImageZoom(imageId, 1);
      });
    }

    function setEvidenceView(viewName) {
      if (!currentAnalysisImages[viewName]) return;

      evidenceImage.src = currentAnalysisImages[viewName];
      evidenceTitle.textContent = evidenceDetails[viewName].title;
      evidenceCaption.textContent = evidenceDetails[viewName].caption;
      setImageZoom('evidence-image', 1);

      document.querySelectorAll('.evidence-tab').forEach((button) => {
        button.classList.toggle('active', button.dataset.view === viewName);
      });
    }

    function setAdvancedMode(enabled) {
      advancedEvidenceTabs.hidden = !enabled;
      advancedModeToggle.setAttribute('aria-expanded', String(enabled));
      advancedModeToggle.classList.toggle('active', enabled);
      advancedModeToggle.textContent = enabled ? 'Simple mode' : 'Advanced mode';

      // Returning to simple mode always restores the user-friendly highlight.
      if (!enabled) setEvidenceView('highlight');
    }

    advancedModeToggle.addEventListener('click', () => {
      setAdvancedMode(advancedModeToggle.getAttribute('aria-expanded') !== 'true');
    });

    document.querySelectorAll('.zoom-controls').forEach((controls) => {
      controls.addEventListener('click', (event) => {
        const button = event.target.closest('button');
        if (!button) return;

        const imageId = controls.dataset.target;
        const currentZoom = zoomLevels[imageId] || 1;

        if (button.dataset.action === 'in') {
          setImageZoom(imageId, currentZoom + zoomStep);
        } else if (button.dataset.action === 'out') {
          setImageZoom(imageId, currentZoom - zoomStep);
        } else {
          setImageZoom(imageId, 1);
        }
      });
    });

    document.querySelectorAll('.evidence-tab').forEach((button) => {
      button.addEventListener('click', () => {
        setEvidenceView(button.dataset.view);
      });
    });

    document.querySelectorAll('.image-viewer').forEach((viewer) => {
      viewer.addEventListener('wheel', (event) => {
        const image = viewer.querySelector('.zoomable-image');
        if (!image) return;

        event.preventDefault();
        const currentZoom = zoomLevels[image.id] || 1;
        const nextZoom = event.deltaY < 0 ? currentZoom + zoomStep : currentZoom - zoomStep;
        setImageZoom(image.id, nextZoom, event);
      }, { passive: false });

      let isDragging = false;
      let startX = 0;
      let startY = 0;
      let scrollLeft = 0;
      let scrollTop = 0;

      viewer.addEventListener('mousedown', (event) => {
        const image = viewer.querySelector('.zoomable-image');
        if (!image || (zoomLevels[image.id] || 1) <= 1) return;

        isDragging = true;
        viewer.classList.add('dragging');
        startX = event.pageX;
        startY = event.pageY;
        scrollLeft = viewer.scrollLeft;
        scrollTop = viewer.scrollTop;
      });

      viewer.addEventListener('mousemove', (event) => {
        if (!isDragging) return;

        event.preventDefault();
        viewer.scrollLeft = scrollLeft - (event.pageX - startX);
        viewer.scrollTop = scrollTop - (event.pageY - startY);
      });

      ['mouseup', 'mouseleave'].forEach((eventName) => {
        viewer.addEventListener(eventName, () => {
          isDragging = false;
          viewer.classList.remove('dragging');
        });
      });
    });

    
    function downloadResultsPDF() {
      const node = document.getElementById('preview-container');
      

      if (!node || node.style.display === 'none') {
        alert('No results to download yet. Please analyze an image first.');
        return;
      }

      const oldBg = node.style.backgroundColor;
      if (!oldBg || oldBg === 'transparent') {
        node.style.backgroundColor = '#2c3e50';
      }

      html2canvas(node, { scale: 1 }).then(canvas => {
        const imgData = canvas.toDataURL('image/jpeg', 0.75);

        const { jsPDF } = window.jspdf;

        const pdf = new jsPDF({
          orientation: 'portrait',
          unit: 'pt',
          format: 'a4'
        });

        const pageWidth = pdf.internal.pageSize.getWidth();
        const pageHeight = pdf.internal.pageSize.getHeight();

        const imgWidth = pageWidth - 40;
        const imgHeight = (canvas.height * imgWidth) / canvas.width;

        let y = 20;

        // If content is taller than one page → auto paginate
        if (imgHeight > pageHeight - 40) {
          let heightLeft = imgHeight;
          let position = y;

          while (heightLeft > 0) {
            pdf.addImage(imgData, 'JPEG', 20, position, imgWidth, imgHeight);
            heightLeft -= pageHeight;
            position -= pageHeight;

            if (heightLeft > 0) pdf.addPage();
          }
        } else {
          pdf.addImage(imgData, 'JPEG', 20, y, imgWidth, imgHeight);
        }

        pdf.save(`tampering_analysis_report_${uploadedFilename}.pdf`);

        node.style.backgroundColor = oldBg;
      }).catch(err => {
        node.style.backgroundColor = oldBg;
        alert('Download failed: ' + err.message);
      });
    }
    

    function uploadFile(file) {
      uploadedFilename = file.name.replace(/\.[^/.]+$/, "");
      if (!file.type.startsWith('image/')) {
        alert('Please upload an image file');
        return;
      }

      const formData = new FormData();
      formData.append('file', file);

      loading.style.display = 'block';
      previewContainer.style.display = 'none';
      resultDiv.innerHTML = '';

      fetch('/upload', { method: 'POST', body: formData })
        .then(r => r.json())
        .then(data => {
          loading.style.display = 'none';

          if (data.error) {
            resultDiv.innerHTML = `<p style="color:#e74c3c;">Error: ${data.error}</p>`;
            previewContainer.style.display = 'block';
            return;
          }

          originalImage.src = data.original_image;
          currentAnalysisImages = {
            highlight: data.highlight_image || data.overlay_image,
            overlay: data.overlay_image,
            ela: data.ela_image,
            noise: data.noise_image
          };
          setAdvancedMode(false);
          resetAllZooms();

          previewContainer.style.display = 'block';

          const authenticProb = Number(data.authentic_prob || 0).toFixed(2);
          const tamperedProb = Number(data.tampered_prob || 0).toFixed(2);
          const suspiciousCoverage = Number(data.suspicious_coverage || 0).toFixed(2);
          resultDiv.innerHTML = `
            <h3>Analysis Results</h3>

            <div class="confidence-block">
              <div class="confidence-labels">
                <span>Authentic ${authenticProb}%</span>
                <span>Tampered ${tamperedProb}%</span>
              </div>
              <div class="confidence-track" aria-label="Model confidence bar">
                <div class="confidence-authentic" style="width:${authenticProb}%;"></div>
                <div class="confidence-tampered" style="width:${tamperedProb}%;"></div>
              </div>
              <p class="confidence-note">
                This bar shows the authenticity and tampering confidence. The forensic highlight image shows suspicious visual traces separately.
              </p>
            </div>

            <div class="confidence-block">
              <div class="confidence-labels">
                <span>Suspicious Region Coverage</span>
                <span>${suspiciousCoverage}%</span>
              </div>
              <div class="confidence-track" aria-label="Suspicious region coverage bar">
                <div class="coverage-fill" style="width:${suspiciousCoverage}%;"></div>
              </div>
              <p class="confidence-note">
                This bar shows how much of the image was highlighted as suspicious by the ELA + noise analysis.
              </p>
            </div>

            <hr style="border:0; border-top:1px solid rgba(255,255,255,0.12); margin: 12px 0;" />

            <p><strong>Final Status:</strong>
              <span class="badge" style="color:${data.final_color};">
                ${data.final_display_status || data.final_status}
              </span>
            </p>

            <p class="muted">${data.explanation}</p>

            <p class="muted" style="margin-top:0.8rem;">
              Note: Coverage is derived from ELA+noise thresholding and may be high due to compression/resizing even in authentic images.
            </p>

           <button class="upload-btn" type="button" onclick="downloadResultsPDF()">
              Download Results
            </button>`;
        })
        .catch(err => {
          loading.style.display = 'none';
          resultDiv.innerHTML = `<p style="color:#e74c3c;">Upload failed: ${err.message}</p>`;
          previewContainer.style.display = 'block';
        });
    }
