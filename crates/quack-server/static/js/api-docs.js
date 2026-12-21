// The API reference page: the vendored Redoc renders the server's own
// OpenAPI document. Its telemetry is switched off here as well as refused
// by the page's content policy, so the page talks to this server only.
import { init } from "./redoc.standalone.js";

const container = document.getElementById("api-docs");
if (container) {
  init(container.dataset.document, { disableTelemetry: true }, container);
}
