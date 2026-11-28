/** `t` in English, for the tests of the pure helpers of the charts (a component is rendered with `renderUi`, which brings the provider). */
import { translate, type Translate } from "../i18n/translate";

export const t = ((key, ...args) => translate("en", key, args[0])) as Translate;
