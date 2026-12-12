import { describe, expect, it } from "vitest";
import { hashAddress, loopbackOrigin, mlflowAddress, mlflowPath } from "./external";

const RUN = "3f2b1c0d9e8a47b6a5c4d3e2f1a0b9c8";

describe("loopbackOrigin: only this machine's loopback", () => {
  it.each([
    ["http://127.0.0.1:5001", "http://127.0.0.1:5001"],
    ["http://127.0.0.1:5001/", "http://127.0.0.1:5001"],
    ["https://localhost:8443", "https://localhost:8443"],
    ["http://localhost", "http://localhost"],
    ["http://[::1]:5001", "http://[::1]:5001"],
    ["http://127.0.0.1:65535", "http://127.0.0.1:65535"],
  ])("accepts %s", (base, origin) => {
    expect(loopbackOrigin(base)).toBe(origin);
  });

  it.each([
    "http://127.0.0.1@evil.example",
    "http://127.0.0.1@evil.example:5001",
    "http://user:pw@127.0.0.1:5001",
    "http://127.0.0.1.evil.example:5001",
    "http://evil.example/127.0.0.1",
    "http://evil.example:5001",
    "http://localhost.evil.example",
    "http://127.0.0.1:5001@evil.example",
    "http://2130706433:5001",
    "http://0x7f000001:5001",
    "http://0x7f.0.0.1:5001",
    "http://0177.0.0.1:5001",
    "http://127.1:5001",
    "http://127.0.0.2:5001",
    "http://[::ffff:127.0.0.1]:5001",
    "http://[::ffff:7f00:1]:5001",
    "http://[0:0:0:0:0:0:0:1]:5001",
    "http://0.0.0.0:5001",
    "javascript:alert(1)",
    "JAVASCRIPT:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd",
    "ftp://127.0.0.1",
    "//127.0.0.1:5001",
    "127.0.0.1:5001",
    "http://127.0.0.1:0",
    "http://127.0.0.1:65536",
    "http://127.0.0.1:99999",
    "http://127.0.0.1:05001",
    "http://127.0.0.1:80",
    "https://localhost:443",
    "http://127.0.0.1:5001/path",
    "http://127.0.0.1:5001/?q=1",
    "http://127.0.0.1:5001/#frag",
    "http://127.0.0.1:5001\\@evil.example",
    "http://127.0.0.1:5001 ",
    " http://127.0.0.1:5001",
    "http://127.0.0.1:5001\n",
    "http://127.0.0.1\t:5001",
    "http://127。0。0。1:5001",
    "",
  ])("rejects %j", (base) => {
    expect(loopbackOrigin(base)).toBeNull();
  });

  it.each([null, undefined, 5001, {}, [], true])("rejects a value that is not text (%j)", (value) => {
    expect(loopbackOrigin(value)).toBeNull();
  });
});

describe("hashAddress and mlflowAddress", () => {
  it("joins a loopback base and a plain path after the hash, and nothing else", () => {
    expect(hashAddress("http://127.0.0.1:5001", "/experiments/1")).toBe("http://127.0.0.1:5001/#/experiments/1");
    for (const path of ["experiments", "/a b", "/a?x=1", "/a#b", "/../x", "/a/../b", "//evil.example", "/a%2F", "/a\\b", "/<x>", ""]) {
      expect(hashAddress("http://127.0.0.1:5001", path), path).toBeNull();
    }
    expect(hashAddress("http://evil.example", "/experiments")).toBeNull();
  });

  it("builds the MLflow screens of the bundled UI from ids of the right shape", () => {
    expect(mlflowPath({ kind: "home" })).toBe("/experiments");
    expect(mlflowPath({ kind: "experiment", experiment: "12" })).toBe("/experiments/12");
    expect(mlflowPath({ kind: "run", run: RUN })).toBe(`/runs/${RUN}`);
    expect(mlflowPath({ kind: "run", run: RUN, experiment: "12" })).toBe(`/experiments/12/runs/${RUN}`);
    expect(mlflowPath({ kind: "model_version", model: "anomaly-iforest", version: 3 })).toBe("/models/anomaly-iforest/versions/3");
    expect(mlflowAddress("http://localhost:5001", { kind: "model_version", model: "fraud-xgboost", version: 1 })).toBe("http://localhost:5001/#/models/fraud-xgboost/versions/1");
  });

  it("makes no address from an id that is not of its kind's shape (a marker, a path, a version out of range)", () => {
    expect(mlflowPath({ kind: "experiment", experiment: "text-sha256:0123456789abcdef" })).toBeNull();
    expect(mlflowPath({ kind: "experiment", experiment: "1/../2" })).toBeNull();
    expect(mlflowPath({ kind: "run", run: "text-sha256:0123456789abcdef" })).toBeNull();
    expect(mlflowPath({ kind: "run", run: RUN.toUpperCase() })).toBeNull();
    expect(mlflowPath({ kind: "run", run: RUN, experiment: "x" })).toBeNull();
    expect(mlflowPath({ kind: "model_version", model: "../x", version: 1 })).toBeNull();
    expect(mlflowPath({ kind: "model_version", model: "text-sha256:0123456789abcdef", version: 1 })).toBeNull();
    for (const version of [0, -1, 1.5, Number.NaN, 2_000_000_000]) expect(mlflowPath({ kind: "model_version", model: "a-b", version }), String(version)).toBeNull();
    expect(mlflowAddress("http://evil.example", { kind: "home" })).toBeNull();
  });
});
