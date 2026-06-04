document.addEventListener("DOMContentLoaded", () => {
    // --- DYNAMIC NEWSPAPER DATE ---
    // Generates the current date in traditional uppercase newspaper format (e.g. WEDNESDAY, JUNE 3, 2026)
    const dateElements = document.querySelectorAll(".dynamic-date");
    if (dateElements.length > 0) {
        const options = { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' };
        const today = new Date().toLocaleDateString('en-US', options).toUpperCase();
        dateElements.forEach(el => {
            el.textContent = today;
        });
    }

    // --- PRINTING PRESS LOADING SEQUENCE ---
    // Replaces generic spinners with 1920s newspaper-printing themed text phases during model verification
    const pressForm = document.getElementById("press-form");
    const pressOverlay = document.getElementById("press-overlay");
    const statusSub = document.getElementById("press-status-sub");

    const printingPhases = [
        "Assembling metallic lead type...",
        "Locking chase and column rules...",
        "Inking cylinder rollers with charcoal ink...",
        "Feeding clean newsprint sheets...",
        "Typesetting the editorial verdict...",
        "Drying fresh carbon print ink...",
        "Folding final morning editions...",
        "Summoning newsboys to distribute papers..."
    ];

    if (pressForm && pressOverlay && statusSub) {
        pressForm.addEventListener("submit", () => {
            // Display printing press overlay
            pressOverlay.classList.add("active");
            
            // Cycle status messages to simulate printing press activity
            let phaseIndex = 0;
            statusSub.textContent = printingPhases[phaseIndex].toUpperCase();
            
            setInterval(() => {
                phaseIndex = (phaseIndex + 1) % printingPhases.length;
                statusSub.textContent = printingPhases[phaseIndex].toUpperCase();
            }, 1800);
        });
    }

    // --- TYPEWRITER KEY SOUNDS OR DEPRESS MICRO-INTERACTIONS ---
    const textarea = document.querySelector(".typewriter-textarea");
    if (textarea) {
        textarea.addEventListener("keydown", (e) => {
            // Simple visual feedback: depress text area border slightly on keystrokes
            textarea.style.borderBottomStyle = "solid";
            setTimeout(() => {
                textarea.style.borderBottomStyle = "dashed";
            }, 80);
        });
    }
});
