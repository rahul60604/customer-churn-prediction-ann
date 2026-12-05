// =====================================
// GET DASHBOARD DATA FROM FLASK
// =====================================

const stats = window.dashboardStats;


// =====================================
// CHURN DISTRIBUTION CHART
// =====================================

const churnCanvas = document.getElementById("churnChart");

if (churnCanvas) {

    new Chart(churnCanvas, {

        type: "doughnut",

        data: {

            labels: ["Churned Customers", "Active Customers"],

            datasets: [{

                data: [
                    stats.churnedCustomers,
                    stats.activeCustomers
                ],

                backgroundColor: [
                    "#ff7900",
                    "#444444"
                ],

                borderWidth: 0

            }]

        },

        options: {

            responsive: true,

            plugins: {

                legend: {

                    position: "bottom",

                    labels: {

                        color: "#ffffff",

                        padding: 20

                    }

                }

            }

        }

    });

}


// =====================================
// CUSTOMER OVERVIEW CHART
// =====================================

const customerCanvas = document.getElementById("customerChart");

if (customerCanvas) {

    new Chart(customerCanvas, {

        type: "bar",

        data: {

            labels: [
                "Total Customers",
                "Churned",
                "Active"
            ],

            datasets: [{

                label: "Number of Customers",

                data: [
                    stats.totalCustomers,
                    stats.churnedCustomers,
                    stats.activeCustomers
                ],

                backgroundColor: [
                    "#ff7900",
                    "#ff9d42",
                    "#777777"
                ],

                borderRadius: 8

            }]

        },

        options: {

            responsive: true,

            plugins: {

                legend: {

                    labels: {

                        color: "#ffffff"

                    }

                }

            },

            scales: {

                x: {

                    ticks: {

                        color: "#ffffff"

                    },

                    grid: {

                        display: false

                    }

                },

                y: {

                    beginAtZero: true,

                    ticks: {

                        color: "#ffffff"

                    },

                    grid: {

                        color: "#333333"

                    }

                }

            }

        }

    });

}


// =====================================
// CUSTOMER CHURN PREDICTION
// =====================================

const predictionForm = document.getElementById("predictionForm");

const resultBox = document.getElementById("result");


predictionForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    resultBox.style.display = "block";

    resultBox.innerHTML = "⏳ Analyzing Customer Data...";


    // Get form data
    const formData = new FormData(predictionForm);

    const customerData = {};

    formData.forEach((value, key) => {

        customerData[key] = value;

    });


    try {

        // Send request to Flask backend
        const response = await fetch("/predict", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify(customerData)

        });


        const result = await response.json();


        if (!response.ok) {

            throw new Error(result.error || "Prediction failed");

        }


        // Display prediction result
        resultBox.innerHTML = `

            <h3>Prediction Result</h3>

            <p>
                <strong>Prediction:</strong>
                ${result.prediction}
            </p>

           <div class="probability-section">

    <p>
        <strong>Churn Probability:</strong>
        ${result.probability}%
    </p>

    <div class="progress-bar">
        <div class="progress-fill"
             style="width: ${result.probability}%">
        </div>
    </div>

</div>

            <p>
                <strong>Risk Level:</strong>
                ${result.risk}
            </p>

        `;


    }

    catch (error) {

        resultBox.innerHTML = `

            <h3>❌ Error</h3>

            <p>${error.message}</p>

        `;

        console.error(error);

    }

});