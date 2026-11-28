import { charts } from "./charts";
import { components } from "./components";
import { chip } from "./chip";
import { format } from "./format";
import { gettingStarted } from "./gettingStarted";
import { links } from "./links";
import { scope } from "./scope";
import { shell } from "./shell";
import { views } from "./views";

/** Every English message. This object is the TYPE of the catalog: `MessageKey` is its keys, and Japanese must have exactly them. */
export const en = {
  ...shell,
  ...format,
  ...components,
  ...charts,
  ...links,
  ...scope,
  ...chip,
  ...gettingStarted,
  ...views,
} as const;

export type MessageKey = keyof typeof en;
