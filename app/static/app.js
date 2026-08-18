const formulario = document.getElementById("formulario");

const resultado = document.getElementById("resultado");
const error = document.getElementById("error");

const probabilidadTexto = document.getElementById("probabilidad");
const prediccionTexto = document.getElementById("prediccion");
const clasificacionTexto = document.getElementById("clasificacion");


formulario.addEventListener("submit", async function (evento) {

    // Evitar que la página se recargue
    evento.preventDefault();


    // Ocultar resultados anteriores
    resultado.classList.add("oculto");
    error.classList.add("oculto");


    // Construir los datos que enviaremos a FastAPI
    const datosCliente = {

        age: Number(document.getElementById("age").value),

        job: document.getElementById("job").value,

        marital: document.getElementById("marital").value,

        education: document.getElementById("education").value,

        balance: Number(
            document.getElementById("balance").value
        ),

        housing: document.getElementById("housing").value,

        loan: document.getElementById("loan").value,

        campaign: Number(
            document.getElementById("campaign").value
        )
    };


    try {

        // Enviar los datos a la API
        const respuesta = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(datosCliente)

        });


        // Convertir respuesta a JSON
        const datos = await respuesta.json();


        // Comprobar si FastAPI respondió con error
        if (!respuesta.ok) {

            throw new Error(
                "La API rechazó los datos ingresados."
            );

        }


        // Convertir probabilidad a porcentaje
        const porcentaje = (
            datos.probability * 100
        ).toFixed(2);


        // Mostrar resultado
        probabilidadTexto.textContent =
            `Probabilidad estimada de contratación: ${porcentaje}%`;


        prediccionTexto.textContent =
            `Predicción: ${datos.prediction}`;


        clasificacionTexto.textContent =
            `Clasificación: ${datos.classification}`;


        resultado.classList.remove("oculto");

    }

    catch (err) {

        error.textContent =
            `Error: ${err.message}`;

        error.classList.remove("oculto");

    }

});