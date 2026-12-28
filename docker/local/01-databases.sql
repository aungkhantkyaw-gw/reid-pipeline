\set ON_ERROR_STOP on
\set reid_password `cat /run/secrets/reid_password`
CREATE ROLE reid_app LOGIN PASSWORD :'reid_password';
CREATE DATABASE reid_pipeline OWNER reid_app;
CREATE DATABASE reid_test OWNER reid_app;

\connect reid_pipeline
CREATE EXTENSION vector WITH SCHEMA public;
\connect reid_test
CREATE EXTENSION vector WITH SCHEMA public;
