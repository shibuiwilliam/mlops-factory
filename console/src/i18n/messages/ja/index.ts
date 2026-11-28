import type { MessageKey } from "../en";
import { charts } from "./charts";
import { components } from "./components";
import { chip } from "./chip";
import { format } from "./format";
import { gettingStarted } from "./gettingStarted";
import { links } from "./links";
import { scope } from "./scope";
import { shell } from "./shell";
import { views } from "./views";

/** Every Japanese message: a key missing here, or one that English does not have, does not compile. */
export const ja: Record<MessageKey, string> = {
  ...shell,
  ...format,
  ...components,
  ...charts,
  ...links,
  ...scope,
  ...chip,
  ...gettingStarted,
  ...views,
};
