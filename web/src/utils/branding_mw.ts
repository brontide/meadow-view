import { PostProcessorModule } from "i18next";

const APP_NAME = "Meadow View";

/**
 * Replaces the app name at the end of page titles, so that the translation
 * files can stay the same as upstream.
 */
export const pageTitleBranding: PostProcessorModule = {
  type: "postProcessor",
  name: "pageTitleBranding",
  process: (value: string, key: string | string[]) =>
    String(key).includes("documentTitle") && typeof value === "string"
      ? value.replace(/Frigate$/, APP_NAME)
      : value,
};
