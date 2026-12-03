const form = document.getElementById("prediction-form");
const ageInput = document.getElementById("age-input");
const predictBtn = document.getElementById("predict-btn");
const resetBtn = document.getElementById("reset-btn");
const errorBox = document.getElementById("error-box");
const resultCard = document.getElementById("result-card");
const resultAgeText = document.getElementById("result-age-text");
const resultLabel = document.getElementById("result-label");
const resultBadge = document.getElementById("result-badge");
const probSection = document.getElementById("probability-section");
const probBuyText = document.getElementById("prob-buy-text");
const probBuyBar = document.getElementById("prob-buy-bar");
const probNotBuyText = document.getElementById("prob-not-buy-text");
const probNotBuyBar = document.getElementById("prob-not-buy-bar");
const resultExplanation = document.getElementById("result-explanation");
const rangeWarning = document.getElementById("range-warning");
const presetButtons = document.querySelectorAll(".preset-btn");

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  resultCard.classList.add("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function resetForm() {
  form.reset();
  clearError();
  resultCard.classList.add("hidden");
  rangeWarning.classList.add("hidden");
  probBuyBar.style.width = "0%";
  probNotBuyBar.style.width = "0%";
  ageInput.focus();
}

function validateAgeClient(rawValue) {
  const trimmed = rawValue.trim();
  if (!trimmed) {
    return { valid: false, message: "Please enter a customer age before predicting." };
  }

  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) {
    return { valid: false, message: "Age must be a valid number." };
  }

  if (parsed < 1 || parsed > 120) {
    return { valid: false, message: "Please enter a realistic age between 1 and 120." };
  }

  return { valid: true, value: parsed };
}

function renderPrediction(data) {
  clearError();
  resultAgeText.textContent = `Age ${data.age}`;
  resultLabel.textContent = data.label;

  if (data.prediction === 1) {
    resultBadge.textContent = "Prediction: 1 (Yes)";
    resultBadge.className = "decision-badge decision-yes";
  } else {
    resultBadge.textContent = "Prediction: 0 (No)";
    resultBadge.className = "decision-badge decision-no";
  }

  if (data.probabilities) {
    const buyPct = data.probabilities.buy;
    const notBuyPct = data.probabilities.not_buy;

    probBuyText.textContent = `${buyPct.toFixed(2)}%`;
    probBuyBar.style.width = `${buyPct}%`;

    probNotBuyText.textContent = `${notBuyPct.toFixed(2)}%`;
    probNotBuyBar.style.width = `${notBuyPct}%`;

    probSection.classList.remove("hidden");
    resultExplanation.textContent =
      `The Logistic Regression model estimates a ${buyPct.toFixed(2)}% chance ` +
      `that a ${data.age}-year-old customer will buy insurance.`;
  } else {
    probSection.classList.add("hidden");
    resultExplanation.textContent =
      `Predicted class for a ${data.age}-year-old customer: ${data.prediction}.`;
  }

  if (data.range_note) {
    rangeWarning.textContent = data.range_note;
    rangeWarning.classList.remove("hidden");
  } else {
    rangeWarning.classList.add("hidden");
  }

  resultCard.classList.remove("hidden");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const check = validateAgeClient(ageInput.value);
  if (!check.valid) {
    showError(check.message);
    return;
  }

  clearError();
  predictBtn.disabled = true;
  predictBtn.textContent = "Predicting...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ age: check.value }),
    });

    const data = await response.json();
    if (!response.ok) {
      showError(data.error || "Could not generate a prediction. Please try again.");
      return;
    }

    renderPrediction(data);
  } catch (err) {
    showError("Unable to reach the server. Please make sure the Flask app is running.");
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Predict";
  }
});

resetBtn.addEventListener("click", resetForm);

presetButtons.forEach((button) => {
  button.addEventListener("click", () => {
    ageInput.value = button.dataset.age || "";
    clearError();
    ageInput.focus();
  });
});
