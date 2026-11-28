/** The `PermitDetail` view's messages (keys `views.permit_detail.<name>`). English is the type of record. */
export const permitDetail = {
  "views.permit_detail.title": "Permit",
  "views.permit_detail.trail_release": "Release",
  "views.permit_detail.not_a_permit": "(not a permit id)",
  "views.permit_detail.note_before":
    "Release permits are view-only here. A permit is issued and revoked with the CLI (",
  "views.permit_detail.note_after":
    ") or on the review screen (:8200), each with its own authentication; the console has no control for either.",
  "views.permit_detail.permit_id": "Permit id",
  "views.permit_detail.case": "Case",
  "views.permit_detail.candidate": "Candidate",
  "views.permit_detail.not_recorded": "not recorded",
  "views.permit_detail.entry_title": "Permit and its status",
  "views.permit_detail.entry_caption": "Permit",
  "views.permit_detail.operations_title": "Operations that used this permit",
  "views.permit_detail.operations_empty": "No deploy or rollback operation names this permit.",
  "views.permit_detail.operations_caption": "Operations that used this permit, newest first",
  "views.permit_detail.operations_more": "Only the newest operations are listed, newest first.",
  "views.permit_detail.releases_title": "Release records that name this permit",
  "views.permit_detail.releases_empty": "No release record names this permit.",
  "views.permit_detail.releases_caption": "Release records that name this permit, newest first",
  "views.permit_detail.releases_more": "Only the newest release records are listed, newest first.",
} as const;
