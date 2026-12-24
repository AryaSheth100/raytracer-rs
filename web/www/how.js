// Before/after pictures: the range input on top moves the divider.
for (const figure of document.querySelectorAll(".compare")) {
  const input = figure.querySelector("input");
  const update = () => figure.style.setProperty("--at", `${input.value}%`);
  input.addEventListener("input", update);
  update(); // browsers restore the last position on reload
}
