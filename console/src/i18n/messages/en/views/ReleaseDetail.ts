/** The `ReleaseDetail` view's messages (keys `views.release_detail.<name>`). English is the type of record. */
export const releaseDetail = {
  "views.release_detail.title": "Release",
  "views.release_detail.trail_release": "Release",
  "views.release_detail.not_a_release": "(not a release id)",
  "views.release_detail.release_id": "Release id",
  "views.release_detail.case": "Case",
  "views.release_detail.candidate": "Candidate",
  "views.release_detail.permit": "Permit",
  "views.release_detail.not_recorded": "not recorded",
  "views.release_detail.route_slot": "Route slot",
  "views.release_detail.slot_current": "the route serves this release now",
  "views.release_detail.slot_retained":
    "the route keeps this release for the keys that are not finished (the other slot of Blue/Green)",
  "views.release_detail.slot_not_routed": "the route of its case, which was read, does not name this release",
  "views.release_detail.slot_unknown":
    "the route document could not be read, or the case has no current route: nothing is known of its slot",
  "views.release_detail.entry_title": "Release record",
  "views.release_detail.entry_empty":
    "No release record was written for this id: it is named only by the operations and the route below.",
  "views.release_detail.entry_caption": "Release record",
  "views.release_detail.operations_title": "Deploy and rollback operations that name this release",
  "views.release_detail.operations_empty": "No operation names this release.",
  "views.release_detail.operations_caption": "Operations that name this release, newest first",
  "views.release_detail.operations_more":
    "Only the newest 50 operations are listed, newest first (a rollback is the newest); older ones are left out.",
  "views.release_detail.routes_title": "Route of the case: Blue/Green slots",
  "views.release_detail.routes_empty": "No route is published for the case of this release.",
  "views.release_detail.routes_caption": "Route of the case of this release",
  "views.release_detail.jobs_title": "Inference jobs that ran on this release",
  "views.release_detail.jobs_empty": "No asynchronous or batch job names this release.",
  "views.release_detail.jobs_unreadable_async":
    "Unreadable: the asynchronous job store could not be read, so the jobs listed are only those of the other store.",
  "views.release_detail.jobs_unreadable_batch":
    "Unreadable: the batch job tables could not be read, so the jobs listed are only those of the other store.",
  "views.release_detail.jobs_more": "Only the newest jobs are listed.",
  "views.release_detail.permit_title": "Permit named by this release",
  "views.release_detail.permit_not_named": "This release names no permit.",
  "views.release_detail.permit_absent": "The release names a permit, but no permit row was found for it.",
  "views.release_detail.permit_caption": "Permit named by this release",
} as const;
